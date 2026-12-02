// Copyright (c) 2026 Hunter L. Allen
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! The checkpoint's storage formats decoded to f32, and the activation quantiser that fills them.
//!
//! [crate::dtype] names the formats and sizes them; this module turns their bytes into numbers.
//! Every decode here is exact: each of these formats stores values that f32 represents without
//! rounding, so a decoded weight is the weight rather than a close copy of it. That is why the tests
//! pin the formats code by code instead of sampling them - a decoder that is wrong in one exponent
//! band, or one that reads an FP4 byte's nibbles in the wrong order, corrupts a real weight silently
//! and the forward pass still produces plausible numbers.
//!
//! The formats, as the released checkpoint stores them (docs/architecture/03-moe.md):
//!
//! - E4M3FN: 1 sign, 4 exponent, 3 mantissa, bias 7. 0x7F and 0xFF are NaN, 0x80 is negative zero,
//!   there are NO infinities, 448 is the largest finite value (kernel.py:44-46) and 2^-9 the
//!   smallest positive one.
//! - E8M0: an unsigned 8-bit exponent with bias 127, 255 the only NaN and no zero at all, so code 0
//!   is 2^-127 - a value f32 holds as a subnormal. This is the scale format, which is why decoding
//!   it must be exact: one value multiplies a whole block of weights.
//! - E2M1: 1 sign, 2 exponent, 1 mantissa, bias 1. The eight magnitudes are 0, 0.5, 1, 1.5, 2, 3, 4
//!   and 6, nibble 0x8 is negative zero, and two values share a byte with the LOW nibble first.
//! - bf16: the top 16 bits of an f32 - the same 1/8/7 fields at the same offsets, not a rounding of
//!   the f32 value.
//! - f32: little-endian IEEE-754 binary32, the identity case.
//!
//! The quantisers at the end are the reference's: kernel.py:41-95 quantises an FP8 activation block
//! and kernel.py:128-181 an FP4 one. Both use the same shape of rule - per-32-element block
//! max-abs, a floor that keeps an all-zero block usable, and an E8M0 scale that is the smallest
//! power of two at least as large as amax divided by the format's maximum, so that a scaled block
//! never needs the saturation the reference applies anyway.
//!
//! Nothing here reads a checkpoint or touches a device: bytes in, floats out.

use crate::dtype::{DType, SCALE_BLOCK};
use crate::parallel::par_chunks_mut;

/// The largest finite E4M3 value (kernel.py:45).
pub const FP8_E4M3_MAX: f32 = 448.0;

/// The largest finite E2M1 magnitude (kernel.py:163).
pub const FP4_E2M1_MAX: f32 = 6.0;

/// The code an E8M0 byte has when it means NaN: the format has exactly one, 255.
pub const E8M0_NAN: u8 = 0xFF;

/// The largest E4M3 code that is a number; 0x7F is the format's positive NaN.
const E4M3_MAX_CODE: u8 = 0x7E;

/// The E4M3 code that means NaN.
const E4M3_NAN: u8 = 0x7F;

/// The largest E2M1 nibble: all sixteen are numbers, so 0x07 is the top of the magnitude grid.
const E2M1_MAX_CODE: u8 = 0x07;

/// The quiet NaN a NaN code decodes to, with the code's sign bit or-ed in.
///
/// The payload is canonical rather than derived from the code because no reference conversion
/// preserves an E4M3 or E8M0 NaN payload; the sign is kept because it costs nothing and IEEE
/// conversion keeps it too, so a negative NaN code stays negative.
const QUIET_NAN: u32 = 0x7FC0_0000;

/// The reciprocal of [FP8_E4M3_MAX], kept as an f32.
///
/// The reference multiplies by this instead of dividing (kernel.py:46, 78), and the product is what
/// picks the scale, so the product is taken in f32 too: at amax = 448 the f32 product rounds to
/// exactly 1.0 and the scale is 1.0, while the exact product is 1.0000000447 and a wider
/// multiplication would be free to answer 2^1 instead.
const FP8_MAX_INV: f32 = 1.0 / FP8_E4M3_MAX;

/// The reciprocal of [FP4_E2M1_MAX], kept as an f32 for the same reason.
const FP4_MAX_INV: f32 = 1.0 / FP4_E2M1_MAX;

/// The floor the reference puts under an FP8 block's max-abs before choosing a scale
/// (kernel.py:76).
///
/// It exists so that an all-zero block still has a usable scale. Without it the scale would be
/// zero, every element of the block would quantise to NaN, and the block would dequantise to NaNs
/// rather than to the zeros it started as. With it, an all-zero block stores 32 zero codes and the
/// scale 2^-22, which dequantises to exactly zero.
pub const ACTIVATION_AMAX_FLOOR: f32 = 1e-4;

/// The floor under an FP4 block's max-abs before choosing a scale (kernel.py:165): six times
/// 2^-126, the point where the scale amax / 6 reaches the smallest normal f32.
pub const FP4_AMAX_FLOOR: f32 = 6.0 * f32::MIN_POSITIVE;

/// The exact power of two 2^exponent, built from the IEEE fields rather than from a library call.
///
/// The domain is the union of what the two formats need: -127 (the E8M0 minimum, which f32 holds as
/// a subnormal and is the reason this is not a shift of the exponent field alone) up to +127 (the
/// E8M0 maximum). Every call site stays inside it by construction.
const fn pow2(exponent: i32) -> f32 {
    debug_assert!(
        exponent >= -127 && exponent <= 127,
        "pow2 is only defined where the formats need it"
    );
    if exponent >= -126 {
        f32::from_bits(((exponent + 127) as u32) << 23)
    } else {
        // Subnormal: 2^-127 is 2^-149 times 2^22, a single mantissa bit set.
        f32::from_bits(1u32 << (exponent + 149))
    }
}

/// Decodes one E4M3 code to the value it stands for.
///
/// Exact by construction: an E4M3 value is a dyadic rational with at most four significant bits
/// (the implicit one plus three), so both branches below are a small integer times a power of two
/// and cannot round. Nothing decodes to an infinity, because the format has none, and the two NaN
/// codes decode to a quiet NaN carrying their sign. The sign is applied after the magnitude rather
/// than written into a sign field so that 0x80 decodes to negative zero.
#[must_use]
pub fn f8e4m3_to_f32(code: u8) -> f32 {
    let negative = code & 0x80 != 0;
    let exponent = (code >> 3) & 0x0F;
    let mantissa = code & 0x07;
    if exponent == 0x0F && mantissa == 0x07 {
        return f32::from_bits(if negative {
            QUIET_NAN | 0x8000_0000
        } else {
            QUIET_NAN
        });
    }
    let magnitude = if exponent == 0 {
        // Subnormal: (mantissa / 8) * 2^-6 = mantissa * 2^-9, exact for a three-bit mantissa.
        f32::from(mantissa) * pow2(-9)
    } else {
        // Normal: (1 + mantissa / 8) * 2^(exponent - 7), exact for a four-bit significand.
        (1.0 + f32::from(mantissa) / 8.0) * pow2(i32::from(exponent) - 7)
    };
    if negative { -magnitude } else { magnitude }
}

/// Decodes one E8M0 code to the value it stands for: 2^(code - 127), or NaN for 255.
///
/// Exact for all 255 finite codes, including both ends: code 0 is 2^-127, which f32 holds as a
/// subnormal, and code 254 is 2^127. The format has no zero and no infinities.
#[must_use]
pub fn f8e8m0_to_f32(code: u8) -> f32 {
    if code == E8M0_NAN {
        return f32::from_bits(QUIET_NAN);
    }
    // The unsigned code is its own exponent: 0 means 2^-127, 254 means 2^127, and both are inside
    // f32's range.
    pow2(i32::from(code) - 127)
}

/// Decodes a bf16 bit pattern to the f32 it is the top half of.
///
/// Nothing is rounded and nothing is lost: bf16 is not merely similar to the high half of an f32,
/// it is those bits, with the same sign, exponent and mantissa fields at the same offsets. Every
/// bf16 value is inside f32's range with eight bits of precision to spare, subnormals included -
/// the smallest bf16 subnormal is 2^-133, well above f32's 2^-149.
#[must_use]
pub const fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// The BF16 bit pattern an f32 rounds to, ties to even, the cast torch's bfloat16 assignment does.
pub fn f32_to_bf16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    // A NaN keeps its high bits and is made quiet; the rounding below would carry the trivially
    // set mantissa bit into the exponent field.
    if value.is_nan() {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let round = 0x7FFF + ((bits >> 16) & 1);
    (bits.wrapping_add(round) >> 16) as u16
}

/// Rounds an f32 to the nearest BF16 value, ties to even, as a bf16 tensor assignment does.
pub fn bf16_round(value: f32) -> f32 {
    f32::from_bits(u32::from(f32_to_bf16_bits(value)) << 16)
}

/// Decodes four little-endian bytes as an f32.
///
/// The checkpoint's F32 tensors are raw binary32 in little-endian order, the layout safetensors
/// uses for every dtype, so this is byte assembly rather than conversion. Every bit pattern is a
/// value, NaNs and infinities included.
#[must_use]
pub const fn f32_from_le_bytes(bytes: [u8; 4]) -> f32 {
    f32::from_bits(u32::from_le_bytes(bytes))
}

/// Decodes one E2M1 nibble to the value it stands for.
///
/// Only the low four bits are read, which is what lets a packed byte's low half be passed straight
/// in; [f4e2m1_pair_to_f32] is the entry point for a whole byte. The eight magnitudes are 0, 0.5,
/// 1, 1.5, 2, 3, 4 and 6, every one of them exact in f32, and nibble 0x8 is negative zero just as
/// code 0x80 is for E4M3. The format has no NaN and no infinity.
#[must_use]
pub fn f4e2m1_to_f32(nibble: u8) -> f32 {
    let nibble = nibble & 0x0F;
    let negative = nibble & 0x08 != 0;
    let exponent = (nibble >> 1) & 0x03;
    let mantissa = nibble & 0x01;
    let magnitude = if exponent == 0 {
        // Subnormal: mantissa * 0.5, so 0.0 or 0.5.
        f32::from(mantissa) * 0.5
    } else {
        // Normal: (1 + mantissa / 2) * 2^(exponent - 1), the eight magnitudes above.
        (1.0 + f32::from(mantissa) * 0.5) * pow2(i32::from(exponent) - 1)
    };
    if negative { -magnitude } else { magnitude }
}

/// Decodes both values of a packed E2M1 byte, LOW nibble first.
///
/// That order is the storage order of torch.float4_e2m1fn_x2, which is what convert.py:181 views
/// the quantised tensor as, and what kernel.py:572 documents as two FP4 values per byte packed
/// along K. Reading the high nibble first would swap every adjacent pair of a weight row and no
/// later stage could detect it, so tests/quant.rs pins all 256 byte values against the nibble
/// table.
#[must_use]
pub fn f4e2m1_pair_to_f32(byte: u8) -> [f32; 2] {
    [f4e2m1_to_f32(byte & 0x0F), f4e2m1_to_f32(byte >> 4)]
}

/// What can go wrong while decoding or quantising.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum QuantError {
    /// The bytes on hand do not match the element count.
    #[error(
        "{} needs {expected} bytes for {elements} elements, but {actual} were given",
        dtype.name()
    )]
    Length {
        /// The format that was asked for.
        dtype: DType,
        /// How many elements were asked for.
        elements: usize,
        /// How many bytes those elements occupy, per [DType::storage_bytes].
        expected: usize,
        /// How many bytes were handed over.
        actual: usize,
    },
    /// The format is named by [DType] but this module does not decode it.
    #[error("{} is not a checkpoint value format, so there is no decoder here", dtype.name())]
    Unsupported {
        /// The format that was asked for.
        dtype: DType,
    },
    /// The element count is not a whole number of scale blocks.
    #[error(
        "{elements} elements is not a whole number of {block}-element blocks",
        block = SCALE_BLOCK
    )]
    BlockSize {
        /// How many elements were handed over.
        elements: usize,
    },
    /// The element count is not a whole number of the caller's tiles.
    #[error("{elements} elements is not a whole number of {tile}-element tiles")]
    TileWidth {
        /// How many elements were handed over.
        elements: usize,
        /// The tile width asked for.
        tile: usize,
    },
    /// A dense operand does not match the width of the weight it multiplies.
    #[error("the input has {actual} values for a {expected}-wide weight")]
    Width {
        /// The weight's column count.
        expected: usize,
        /// How many values the operand holds.
        actual: usize,
    },
}

/// Checks an element count against a byte count using [DType::storage_bytes].
fn check_len(dtype: DType, elements: usize, actual: usize) -> Result<(), QuantError> {
    let expected = dtype.storage_bytes(elements);
    if actual == expected {
        Ok(())
    } else {
        Err(QuantError::Length {
            dtype,
            elements,
            expected,
            actual,
        })
    }
}

/// Checks that a buffer holds whole units of a multi-byte format.
///
/// The element count in the error is rounded up so that the message reads as the tensor the bytes
/// would have to belong to: five bytes of bf16 is three values with one byte missing, not two.
fn check_whole_units(dtype: DType, actual: usize, unit: usize) -> Result<(), QuantError> {
    if actual.is_multiple_of(unit) {
        return Ok(());
    }
    let elements = actual.div_ceil(unit);
    Err(QuantError::Length {
        dtype,
        elements,
        expected: elements * unit,
        actual,
    })
}

/// The element count above which a decode is worth splitting across threads.
///
/// Below it a scoped thread costs more than it saves; the value is a few times a cache line's
/// worth of work per thread, not a tuned constant.
const DECODE_CHUNK: usize = 1 << 13;

/// Decodes `elements` independent values, in parallel over element chunks.
///
/// The format differs per caller; the property every decoder has is that one element is a pure
/// function of its index, so a chunk boundary cannot change a value. That is the whole reason the
/// decoders are safe to parallelise.
fn decode_scan<F>(elements: usize, decode: F) -> Vec<f32>
where
    F: Fn(usize) -> f32 + Sync,
{
    let mut out = vec![0.0f32; elements];
    par_chunks_mut(&mut out, DECODE_CHUNK, |offset, chunk| {
        for (index, slot) in chunk.iter_mut().enumerate() {
            *slot = decode(offset + index);
        }
    });
    out
}

/// Decodes a whole E4M3 buffer: one code per byte, and every byte is a valid code.
#[must_use]
pub fn decode_f8e4m3(bytes: &[u8]) -> Vec<f32> {
    decode_scan(bytes.len(), |index| f8e4m3_to_f32(bytes[index]))
}

/// Decodes a whole E8M0 scale buffer.
///
/// The result is the scales, not the scaled weights: the caller multiplies, in f32, because that is
/// where the reference does it (convert.py:171, kernel.py:85).
#[must_use]
pub fn decode_f8e8m0(bytes: &[u8]) -> Vec<f32> {
    decode_scan(bytes.len(), |index| f8e8m0_to_f32(bytes[index]))
}

/// Decodes a little-endian bf16 buffer.
///
/// # Errors
///
/// [QuantError::Length] when the buffer is not a whole number of two-byte values: half a bf16 is
/// not a value, and padding it with a zero byte would invent one.
pub fn decode_bf16(bytes: &[u8]) -> Result<Vec<f32>, QuantError> {
    check_whole_units(DType::BF16, bytes.len(), 2)?;
    Ok(decode_scan(bytes.len() / 2, |index| {
        let pair = [bytes[index * 2], bytes[index * 2 + 1]];
        bf16_to_f32(u16::from_le_bytes(pair))
    }))
}

/// Decodes a little-endian f32 buffer.
///
/// # Errors
///
/// [QuantError::Length] when the buffer is not a whole number of four-byte values.
pub fn decode_f32(bytes: &[u8]) -> Result<Vec<f32>, QuantError> {
    check_whole_units(DType::F32, bytes.len(), 4)?;
    Ok(decode_scan(bytes.len() / 4, |index| {
        let word = [
            bytes[index * 4],
            bytes[index * 4 + 1],
            bytes[index * 4 + 2],
            bytes[index * 4 + 3],
        ];
        f32_from_le_bytes(word)
    }))
}

/// Decodes a packed E2M1 buffer in element order: a byte's low nibble before its high one.
///
/// A trailing nibble is padding, exactly as [DType::storage_bytes] rounds an odd element count up
/// to a whole byte, so the element count is what says how much of the last byte is real.
///
/// # Errors
///
/// [QuantError::Length] when the buffer is not the size [DType::storage_bytes] computes for
/// elements. Accepting more bytes than that would silently drop values off the end of a tensor.
pub fn decode_f4e2m1(bytes: &[u8], elements: usize) -> Result<Vec<f32>, QuantError> {
    check_len(DType::F4E2M1, elements, bytes.len())?;
    Ok(decode_scan(elements, |index| {
        let byte = bytes[index / 2];
        if index % 2 == 0 {
            f4e2m1_to_f32(byte)
        } else {
            f4e2m1_to_f32(byte >> 4)
        }
    }))
}

/// Decodes elements values of any checkpoint format out of bytes.
///
/// This is the entry point a loader wants: the dtype comes from the tensor plan, the element count
/// from the logical shape, and the one thing that can be wrong is the byte count - which is the
/// check that catches a plan and a shard disagreeing before an uninitialised weight reaches the
/// arithmetic.
///
/// # Errors
///
/// [QuantError::Length] when the buffer is not [DType::storage_bytes] long for the element count;
/// [QuantError::Unsupported] for [DType::F16], which dtype.rs names for completeness but the
/// released checkpoint never uses, so no decoder is asserted for it here rather than an untested
/// one being shipped.
pub fn decode(dtype: DType, bytes: &[u8], elements: usize) -> Result<Vec<f32>, QuantError> {
    match dtype {
        // Every fixed-width arm checks the length against the element count, not merely against a
        // whole number of units: `decode_f32` and `decode_bf16` will happily decode eight bytes as
        // two f32s, which is a correct decoding of the wrong tensor. A caller that asks for one
        // element and hands over eight bytes has a plan and a shard that disagree, and that is the
        // one failure this function exists to catch.
        DType::F32 => {
            check_len(dtype, elements, bytes.len())?;
            decode_f32(bytes)
        }
        DType::BF16 => {
            check_len(dtype, elements, bytes.len())?;
            decode_bf16(bytes)
        }
        DType::F8E4M3 => {
            check_len(dtype, elements, bytes.len())?;
            Ok(decode_f8e4m3(bytes))
        }
        DType::F8E8M0 => {
            check_len(dtype, elements, bytes.len())?;
            Ok(decode_f8e8m0(bytes))
        }
        DType::F4E2M1 => decode_f4e2m1(bytes, elements),
        // U8 is a raw container format (ModelOpt's packed NVFP4 weight); the model pack owns its
        // block decoding. I64 is a derived constant table, never arithmetic.
        DType::F16 | DType::U8 | DType::I64 => Err(QuantError::Unsupported { dtype }),
    }
}

/// The E8M0 code of the smallest E8M0 value at least as large as value.
///
/// This is the reference's scale rule in one function. Its fast_round_scale (kernel.py:36-37) takes
/// the ceiling of the base-2 logarithm by reading the exponent of the f32 product and adding one
/// when the mantissa is nonzero, and its fast_pow2 then builds that power of two; the cast to E8M0
/// at kernel.py:91 is exact because what is being cast is already a power of two. So the code
/// returned here is the byte the reference stores for a value it computed the same way.
///
/// Two inputs cannot come out of that rule and are still defined, because this is public: a
/// non-positive value returns code 0, the smallest E8M0 value (the format has no zero), and a value
/// of 2^127 or more returns 254, which is 2^127 - the largest code the format has. Everything above
/// 2^127 saturates there, 1.5 * 2^127 and 2^128 alike, because no larger power of two is
/// expressible. NaN returns
/// [E8M0_NAN]. The reference's fast_log2_ceil is wrong for subnormal products - it reports 2^-126
/// for any of them (kernel.py:22-27) - but neither quantiser below can produce one: their floors
/// keep every scale at or above 2^-126. This function reads the band correctly instead of
/// reproducing that, and the divergence is unreachable from the checkpoint.
#[must_use]
pub fn e8m0_encode_ceil(value: f32) -> u8 {
    if value.is_nan() {
        return E8M0_NAN;
    }
    if value <= 0.0 {
        return 0;
    }
    let bits = value.to_bits();
    let field = ((bits >> 23) & 0xFF) as i32;
    let mantissa = bits & 0x007F_FFFF;
    let exponent = if field == 0 {
        // Subnormal: the value is mantissa * 2^-149, so the ceiling of its logarithm is the index of
        // its highest set bit, one higher again when a lower bit is also set.
        let highest = 31 - mantissa.leading_zeros() as i32;
        -149 + highest + i32::from(mantissa.count_ones() > 1)
    } else {
        field - 127 + i32::from(mantissa != 0)
    };
    (exponent + 127).clamp(0, 254) as u8
}

/// Encodes an f32 as the nearest E4M3 code, ties going to the even mantissa.
///
/// Saturation matches the reference's clamp to +/-448 before the cast (kernel.py:89): a value at or
/// beyond the top of the range becomes 0x7E, the largest finite code, and never the NaN at 0x7F. A
/// NaN input is the one thing the reference's clamp cannot produce and is encoded as 0x7F.
///
/// The search is a bisection because the finite codes 0x00..=0x7E are strictly increasing in
/// magnitude, so the nearest code is one of the two around the insertion point; the tie between two
/// equally distant codes is broken on the low mantissa bit, which is what round-to-nearest-even
/// means. Distances are compared in f64: an E4M3 value has four significant bits and the input
/// twenty-four, so the difference of two neighbours - the only difference that can decide the
/// answer - is exact.
#[must_use]
pub fn e4m3_encode(value: f32) -> u8 {
    if value.is_nan() {
        return E4M3_NAN;
    }
    let magnitude = f64::from(value.abs());
    // Bisect for the smallest code whose value is at least the magnitude. When the magnitude is
    // above 448 no code qualifies and the search settles on 0x7E on its own: saturation falls out
    // of the same loop.
    let mut low = 0u8;
    let mut high = E4M3_MAX_CODE;
    while low < high {
        let middle = low.midpoint(high);
        if f64::from(f8e4m3_to_f32(middle)) < magnitude {
            low = middle + 1;
        } else {
            high = middle;
        }
    }
    let mut best = low;
    if low > 0 {
        let above = f64::from(f8e4m3_to_f32(low));
        let below = f64::from(f8e4m3_to_f32(low - 1));
        let (distance_below, distance_above) = (magnitude - below, above - magnitude);
        if distance_below < distance_above
            || (distance_below == distance_above && (low - 1).is_multiple_of(2))
        {
            best = low - 1;
        }
    }
    if value.is_sign_negative() {
        best | 0x80
    } else {
        best
    }
}

/// The E4M3 code nearest an f32 by bit arithmetic: round to nearest, ties to the even mantissa,
/// saturating at the top of the range (0x7E, never the NaN code at 0x7F), a NaN encoded as 0x7F.
///
/// This is [e4m3_encode]'s answer without the bisection: the activation quantiser runs it once per
/// element on every seam, and the search over the 127 finite codes made that row several times more
/// expensive than the conversion it denotes. [e4m3_encode] remains the definition and the oracle;
/// the tests compare the two bit for bit, exhaustively over every f32 bit pattern as well as on the
/// shipped rows.
#[must_use]
fn e4m3_encode_bits(value: f32) -> u8 {
    let bits = value.to_bits();
    let sign = (bits >> 31) & 1;
    let exponent = (bits >> 23) & 0xFF;
    let mantissa = bits & 0x007F_FFFF;
    let sign_byte = (sign << 7) as u8;
    let magnitude = bits & 0x7FFF_FFFF;

    if magnitude < 0x0080_0000 {
        // Zero and f32 subnormals: the E4M3 subnormal step is 2^-9, and a tie at exactly 2^-10
        // rounds to the even code, which is zero.
        let rounds_up = f32::from_bits(magnitude) > 0.000_976_562_5;
        return sign_byte | u8::from(rounds_up);
    }
    if exponent == 0xFF {
        if mantissa != 0 {
            return E4M3_NAN; // the canonical positive quiet NaN for either sign
        }
        return sign_byte | E4M3_MAX_CODE;
    }

    let significand = 0x0080_0000 | mantissa;
    let unbiased = exponent as i32 - 127;

    // The subnormal range is handled first, from the unrounded significand: the code is
    // round(significand / 2^(14 - unbiased)) because the step is 2^-9. A value that rounds up to
    // 2^-6 is then a tie at the subnormal boundary, and deriving it from the carried exponent (as
    // the normal path does) would round it a full step too high.
    if unbiased < -6 {
        let shift = 14 - unbiased;
        if shift >= 32 {
            return sign_byte;
        }
        let code = significand >> shift;
        let tail = significand & ((1u32 << shift) - 1);
        let half = 1u32 << (shift - 1);
        let mut rounded = code;
        if tail > half || (tail == half && (rounded & 1) != 0) {
            rounded += 1;
        }
        if rounded >= 8 {
            return sign_byte | 0x08; // 2^-6, the smallest normal
        }
        return sign_byte | rounded as u8;
    }

    // Normal range: E4M3 keeps three of the 23 mantissa bits, so the rounding point is bit 20 of
    // the 24-bit significand.
    let mut kept = significand >> 20;
    let remainder = significand & 0x000F_FFFF;
    let mut exponent_value = unbiased;
    if remainder > 0x0008_0000 || (remainder == 0x0008_0000 && (kept & 1) != 0) {
        kept += 1;
    }
    if kept == 16 {
        kept = 8;
        exponent_value += 1;
    }
    // Saturation: exponent field 15 with mantissa field 7 is the E4M3 NaN, so a value that rounds
    // up to 1.875 * 2^8 (= 480) has nowhere to go and saturates to 448, exactly as the bisection
    // settles on 0x7E for anything at or past the top of the range.
    if exponent_value > 8 || (exponent_value == 8 && kept == 15) {
        return sign_byte | E4M3_MAX_CODE;
    }
    let exponent_field = (exponent_value + 7) as u32;
    let mantissa_field = kept - 8;
    sign_byte | ((exponent_field as u8) << 3) | mantissa_field as u8
}

/// Encodes an f32 as the nearest E2M1 nibble, ties going to the even mantissa.
///
/// The same shape as [e4m3_encode] over a grid of eight magnitudes, saturated at 6. The format has
/// no NaN, so a NaN input saturates to 0x7 the way an infinity does; the reference clamps to +/-6
/// before its cast (kernel.py:163-166), which gives the same answer for every value that can
/// actually reach the cast.
#[must_use]
pub fn f4e2m1_encode(value: f32) -> u8 {
    if value.is_nan() {
        // This format has no NaN code, so a NaN saturates to the largest magnitude instead of
        // propagating: the reference clamps to +/-6 before its cast, and this is that clamp's
        // answer for the one input it cannot produce.
        return E2M1_MAX_CODE;
    }
    let magnitude = f64::from(value.abs());
    let mut low = 0u8;
    let mut high = E2M1_MAX_CODE;
    while low < high {
        let middle = low.midpoint(high);
        if f64::from(f4e2m1_to_f32(middle)) < magnitude {
            low = middle + 1;
        } else {
            high = middle;
        }
    }
    let mut best = low;
    if low > 0 {
        let above = f64::from(f4e2m1_to_f32(low));
        let below = f64::from(f4e2m1_to_f32(low - 1));
        let (distance_below, distance_above) = (magnitude - below, above - magnitude);
        if distance_below < distance_above
            || (distance_below == distance_above && (low - 1).is_multiple_of(2))
        {
            best = low - 1;
        }
    }
    if value.is_sign_negative() {
        best | 0x08
    } else {
        best
    }
}

/// One FP8 E4M3 tensor with the E8M0 scale of each 32-element block.
///
/// The fields are private because the two lengths have to agree: the codes are a whole number of
/// blocks long and there is exactly one scale per block, which is what lets [Self::dequantize]
/// index without a fallible case. The only way to build one is [quantize_activation_fp8].
#[derive(Debug, Clone, PartialEq)]
pub struct QuantisedFp8 {
    /// One E4M3 code per element, in element order.
    codes: Vec<u8>,
    /// One E8M0 code per [SCALE_BLOCK] elements, in block order.
    scales: Vec<u8>,
}

impl QuantisedFp8 {
    /// The E4M3 codes, one per element.
    #[must_use]
    pub fn codes(&self) -> &[u8] {
        &self.codes
    }

    /// The E8M0 scale codes, one per 32-element block.
    #[must_use]
    pub fn scales(&self) -> &[u8] {
        &self.scales
    }

    /// How many elements this tensor holds.
    #[must_use]
    pub fn elements(&self) -> usize {
        self.codes.len()
    }

    /// Dequantises exactly as the reference does: every code times its block's scale, in f32
    /// (convert.py:171, kernel.py:85).
    ///
    /// The multiplication is by a power of two, so it is exact for every code in range; it rounds
    /// only where the reference also rounds, at the edges of f32's range.
    #[must_use]
    pub fn dequantize(&self) -> Vec<f32> {
        self.codes
            .iter()
            .enumerate()
            .map(|(index, &code)| {
                f8e4m3_to_f32(code) * f8e8m0_to_f32(self.scales[index / SCALE_BLOCK])
            })
            .collect()
    }
}

/// One FP4 E2M1 tensor, packed two values per byte with the low nibble first, and the E8M0 scale of
/// each 32-element block.
#[derive(Debug, Clone, PartialEq)]
pub struct QuantisedFp4 {
    /// The packed nibbles: element 2i in the low half of byte i, element 2i+1 in the high half.
    packed: Vec<u8>,
    /// One E8M0 code per [SCALE_BLOCK] elements, in block order.
    scales: Vec<u8>,
    /// How many elements the packed bytes hold; the last byte's high nibble is padding when this is
    /// odd.
    elements: usize,
}

impl QuantisedFp4 {
    /// The packed bytes, two elements each except possibly the last.
    #[must_use]
    pub fn packed(&self) -> &[u8] {
        &self.packed
    }

    /// The E8M0 scale codes, one per 32-element block.
    #[must_use]
    pub fn scales(&self) -> &[u8] {
        &self.scales
    }

    /// How many elements this tensor holds.
    #[must_use]
    pub fn elements(&self) -> usize {
        self.elements
    }

    /// Dequantises in element order, reading each byte's low nibble first, and multiplies by the
    /// block's scale in f32.
    #[must_use]
    pub fn dequantize(&self) -> Vec<f32> {
        (0..self.elements)
            .map(|index| {
                let byte = self.packed[index / 2];
                let nibble = if index % 2 == 0 { byte } else { byte >> 4 };
                f4e2m1_to_f32(nibble) * f8e8m0_to_f32(self.scales[index / SCALE_BLOCK])
            })
            .collect()
    }
}

/// The E8M0 scale code the reference picks for one block: 2^ceil(log2(amax * max_inv)).
///
/// The max-abs is raised to the floor first (kernel.py:76, 165) and the product is taken in f32
/// because that is the value whose exponent and mantissa the reference inspects.
fn block_scale_code(block: &[f32], max_inv: f32, floor: f32) -> u8 {
    let amax = block
        .iter()
        .fold(0.0f32, |acc, &value| acc.max(value.abs()))
        .max(floor);
    e8m0_encode_ceil(amax * max_inv)
}

/// Quantises an f32 slice as FP8 E4M3 with one E8M0 scale per 32 elements.
///
/// This is the reference's activation quantiser: kernel.py:41-95 with block_size 32,
/// round_scale True and scale_dtype torch.float8_e8m0fnu, which is the combination the FP8 GEMMs
/// use for their A operand. The rule, in the reference's order:
///
/// 1. amax is the largest absolute value in the block, raised to [ACTIVATION_AMAX_FLOOR] (1e-4);
/// 2. the scale is 2^ceil(log2(amax / 448)) - the smallest power of two that keeps the scaled block
///    inside +/-448 - stored as the E8M0 byte that is exactly that power of two;
/// 3. each element is clamped to +/-448 after division and rounded to the nearest E4M3 code, ties
///    to the even mantissa.
///
/// The all-zero block case is step 1's floor: amax is 1e-4 rather than 0, the scale is 2^-22 rather
/// than zero, and the block quantises to 32 zero codes that dequantise back to exactly zero. The
/// floor is not a hack to avoid a division by zero - it is what the reference does, and it is why a
/// zero block survives a round trip instead of turning into NaN.
///
/// Step 3's encoder is [e4m3_encode_bits], not [e4m3_encode]'s bisection over the 127 finite codes.
/// They are the same function of the f32 bits - nearest code, ties to the even mantissa, saturation
/// falling out of the same carry - and the tests pin that over every finite code and its neighbours,
/// the BF16 ties, NaN payloads, +-inf, the saturation boundary, 200k random bit patterns, and (in
/// the ignored release test) all 2^32 f32 bit patterns. [e4m3_encode] stays as the definition and the
/// oracle; this is a hot path (it is the FFN seam's quantise, and a GEMM's whole A operand), and the
/// bisection costs eight decodes per value.
///
/// # Errors
///
/// [QuantError::BlockSize] when the element count is not a whole number of blocks. The reference
/// asserts N % block_size == 0 (kernel.py:108) rather than quantising a short block, because a
/// short block would get a scale computed from fewer elements than the block it claims to scale.
pub fn quantize_activation_fp8(values: &[f32]) -> Result<QuantisedFp8, QuantError> {
    if !values.len().is_multiple_of(SCALE_BLOCK) {
        return Err(QuantError::BlockSize {
            elements: values.len(),
        });
    }
    let mut codes = Vec::with_capacity(values.len());
    let mut scales = Vec::with_capacity(values.len() / SCALE_BLOCK);
    for block in values.as_chunks::<SCALE_BLOCK>().0 {
        let code = block_scale_code(block, FP8_MAX_INV, ACTIVATION_AMAX_FLOOR);
        scales.push(code);
        // Dividing by the decoded scale rather than by the power of two the code came from is the
        // same number: an E8M0 code is exact, and the reference's own cast of that power of two to
        // E8M0 is exact as well.
        let scale = f8e8m0_to_f32(code);
        for &value in block {
            codes.push(e4m3_encode_bits(
                (value / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX),
            ));
        }
    }
    Ok(QuantisedFp8 { codes, scales })
}

/// [quantize_activation_fp8] with the BF16 narrowing fused into its blocks.
///
/// The seam path narrows a row to BF16 before quantising it (the released W8A8 rule: the activation
/// is a BF16 module output). This is that composition in one pass - each value is rounded with
/// [bf16_round] before its block scale is chosen and before it is divided - and it produces the
/// bytes of quantize_activation_fp8 over the narrowed row. The encoder inside is
/// [e4m3_encode_bits], whose answers the tests pin to [e4m3_encode].
///
/// The per-element divide stays a divide: it is the reference's operation, and a reciprocal
/// multiply would be a second rounding to argue about rather than the same one.
///
/// # Errors
///
/// [QuantError::BlockSize] when the element count is not a whole number of [SCALE_BLOCK]s.
pub fn quantize_activation_fp8_narrowed(values: &[f32]) -> Result<QuantisedFp8, QuantError> {
    if !values.len().is_multiple_of(SCALE_BLOCK) {
        return Err(QuantError::BlockSize {
            elements: values.len(),
        });
    }
    let mut codes = Vec::with_capacity(values.len());
    let mut scales = Vec::with_capacity(values.len() / SCALE_BLOCK);
    for block in values.as_chunks::<SCALE_BLOCK>().0 {
        let mut block_values = [0.0f32; SCALE_BLOCK];
        for (narrowed, value) in block_values.iter_mut().zip(block) {
            *narrowed = bf16_round(*value);
        }
        let code = block_scale_code(&block_values, FP8_MAX_INV, ACTIVATION_AMAX_FLOOR);
        scales.push(code);
        let scale = f8e8m0_to_f32(code);
        for value in block_values {
            codes.push(e4m3_encode_bits(
                (value / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX),
            ));
        }
    }
    Ok(QuantisedFp8 { codes, scales })
}

/// Quantises an f32 row as FP8 E4M3 with one f32 scale per `tile` elements: the codes, then the
/// scales.
///
/// This is the dynamic activation rule of square-tile FP8 checkpoints whose activation scales are
/// not rounded, GLM-5.3-Flash's `activation_scheme: dynamic` over 128x128 weight tiles: the
/// `act_quant` of transformers' fine-grained FP8 integration and vLLM's per-token-group quantiser.
/// It differs from [quantize_activation_fp8] in the scale, not the encoder. Per tile:
///
/// 1. the scale is `amax * (1/448)` in f32 (the producer's folded constant, not the IEEE
///    quotient), with no floor and no rounding to a power of two;
/// 2. each element is divided by it, clamped to +/-448 (the division can land a rounding step
///    past it), and rounded to the nearest E4M3 code, ties to the even mantissa.
///
/// An all-zero tile has amax 0. transformers divides by the zero scale and gets NaN codes; vLLM
/// floors amax at 1e-10 and gets zero codes. This takes vLLM's answer, zero codes with a zero
/// scale: the tile is exactly zero either way, and a NaN would only poison the product.
///
/// `code * scale` is the operand a W8A8 GEMM multiplies the weight tiles by, in exact arithmetic.
///
/// # Errors
///
/// [QuantError::TileWidth] when `tile` is zero or the row is not a whole number of tiles: the
/// reference asserts that rather than scaling a short tile.
pub fn quantize_activation_fp8_tiles(
    values: &[f32],
    tile: usize,
) -> Result<(Vec<u8>, Vec<f32>), QuantError> {
    if tile == 0 || !values.len().is_multiple_of(tile) {
        return Err(QuantError::TileWidth {
            elements: values.len(),
            tile,
        });
    }
    let mut codes = Vec::with_capacity(values.len());
    let mut scales = Vec::with_capacity(values.len() / tile);
    for block in values.chunks(tile) {
        let amax = block
            .iter()
            .fold(0.0f32, |amax, value| amax.max(value.abs()));
        // Match Triton/CUDA constant-division folding (`amax * (1.0 / 448.0)`), which shifts
        // exact E4M3 midpoints (e.g. 3/4 * amax -> 336) by 1 f32 ULP relative to IEEE `amax / 448`.
        let scale = amax * (1.0f32 / FP8_E4M3_MAX);
        scales.push(scale);
        for &value in block {
            codes.push(if scale == 0.0 {
                0
            } else {
                e4m3_encode_bits((value / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX))
            });
        }
    }
    Ok((codes, scales))
}

/// Quantises a row-major `[rows, columns]` weight to E4M3 over 128 x 128 tiles, the form of
/// GLM-5.3-Flash's FP8 projections (`weight` E4M3, `weight_scale_inv` f32
/// `[ceil(rows / 128)][columns / 128]`): per tile the scale is `amax * (1/448)` in f32, as
/// [quantize_activation_fp8_tiles] takes it, and each element `e4m3(clamp(value / scale))`, ties to
/// the even mantissa. A short last band of rows is scaled over the rows it holds; an all-zero tile
/// gets zero codes and a zero scale. `code * scale` is the value a W8A8 projection multiplies.
///
/// This is for weights released only in a wider type (a BF16 drafter beside an FP8 target): the
/// codes and scales are a quantisation of the release, not values it stored.
///
/// # Errors
///
/// [QuantError::TileWidth] when the columns are not whole 128-wide tiles, and
/// [QuantError::Width] when `values` does not hold `rows * columns` values.
pub fn quantize_weight_fp8_tiles(
    values: &[f32],
    rows: usize,
    columns: usize,
) -> Result<(Vec<u8>, Vec<f32>), QuantError> {
    const TILE: usize = 128;
    if columns == 0 || !columns.is_multiple_of(TILE) {
        return Err(QuantError::TileWidth {
            elements: columns,
            tile: TILE,
        });
    }
    if values.len() != rows * columns {
        return Err(QuantError::Width {
            expected: rows * columns,
            actual: values.len(),
        });
    }
    let across = columns / TILE;
    let mut codes = vec![0u8; values.len()];
    let mut scales = vec![0.0f32; rows.div_ceil(TILE) * across];
    for (band, (band_values, band_codes)) in values
        .chunks(TILE * columns)
        .zip(codes.chunks_mut(TILE * columns))
        .enumerate()
    {
        let band_rows = band_values.len() / columns;
        for tile in 0..across {
            let span = tile * TILE..(tile + 1) * TILE;
            let amax = (0..band_rows).fold(0.0f32, |amax, row| {
                band_values[row * columns..][span.clone()]
                    .iter()
                    .fold(amax, |amax, value| amax.max(value.abs()))
            });
            let scale = amax * (1.0f32 / FP8_E4M3_MAX);
            scales[band * across + tile] = scale;
            if scale == 0.0 {
                continue;
            }
            for row in 0..band_rows {
                let at = row * columns + tile * TILE;
                for (code, &value) in band_codes[at..at + TILE]
                    .iter_mut()
                    .zip(&band_values[at..at + TILE])
                {
                    *code = e4m3_encode_bits((value / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX));
                }
            }
        }
    }
    Ok((codes, scales))
}

/// The values [quantize_activation_fp8_tiles] stands for: each code times its tile's scale, in
/// f32, which is the operand a W8A8 GEMM multiplies the weight tiles by.
///
/// # Errors
///
/// As [quantize_activation_fp8_tiles].
pub fn dequantized_activation_fp8_tiles(
    values: &[f32],
    tile: usize,
) -> Result<Vec<f32>, QuantError> {
    let (codes, scales) = quantize_activation_fp8_tiles(values, tile)?;
    Ok(codes
        .iter()
        .enumerate()
        .map(|(index, code)| f8e4m3_to_f32(*code) * scales[index / tile])
        .collect())
}

/// Quantises an f32 slice as FP4 E2M1, packed two per byte, with one E8M0 scale per 32 elements.
///
/// This is the reference's FP4 activation quantiser (kernel.py:128-181), the one the routed-expert
/// GEMMs use for their A operand. It is [quantize_activation_fp8] with two differences, both the
/// reference's: the floor is [FP4_AMAX_FLOOR] (6 * 2^-126, so an all-zero block gets the scale
/// 2^-126, the smallest normal) and the clamp is +/-6, the largest E2M1 magnitude. Element 2i is
/// written into the low nibble of byte i and element 2i+1 into the high nibble, which is the
/// packing [f4e2m1_pair_to_f32] and [decode_f4e2m1] undo.
///
/// # Errors
///
/// [QuantError::BlockSize] when the element count is not a whole number of blocks.
pub fn quantize_activation_fp4(values: &[f32]) -> Result<QuantisedFp4, QuantError> {
    if !values.len().is_multiple_of(SCALE_BLOCK) {
        return Err(QuantError::BlockSize {
            elements: values.len(),
        });
    }
    let mut packed = vec![0u8; values.len().div_ceil(2)];
    let mut scales = Vec::with_capacity(values.len() / SCALE_BLOCK);
    for (block_index, block) in values.as_chunks::<SCALE_BLOCK>().0.iter().enumerate() {
        let code = block_scale_code(block, FP4_MAX_INV, FP4_AMAX_FLOOR);
        scales.push(code);
        let scale = f8e8m0_to_f32(code);
        for (offset, &value) in block.iter().enumerate() {
            let index = block_index * SCALE_BLOCK + offset;
            let nibble = f4e2m1_encode((value / scale).clamp(-FP4_E2M1_MAX, FP4_E2M1_MAX));
            packed[index / 2] |= if index.is_multiple_of(2) {
                nibble
            } else {
                nibble << 4
            };
        }
    }
    Ok(QuantisedFp4 {
        packed,
        scales,
        elements: values.len(),
    })
}

/// The per-row global of the four-over-six NVFP4 activation rule, `6 * 256`: the `fouroversix`
/// package's per-tensor global (`amax / (6 * 256)`), which the release takes per row.
pub const FOUR_OVER_SIX_GLOBAL: f32 = 1536.0;
/// The block the four-over-six rule chooses one scale for.
pub const FOUR_OVER_SIX_BLOCK: usize = 16;
/// The block of the MXFP8 activation rule.
pub const MXFP8_ACTIVATION_BLOCK: usize = 32;

/// The largest magnitude in `row`, the per-row amax of [four_over_six_row]. NaN is ignored, as the
/// device's `fmaxf` chain ignores it.
#[must_use]
pub fn row_amax(row: &[f32]) -> f32 {
    row.iter().fold(0.0f32, |amax, value| amax.max(value.abs()))
}

/// Replaces `row` with its four-over-six NVFP4 fake quantization (Inkling-2-Small's released
/// `required_activation_quantization` for its NVFP4 experts: `amax_type = per_token`,
/// `block_size = 16`, `scale_dtype = float8_e4m3fn`, `scale_selection_rule = fouroversix_mae`), the
/// rule SGLang's `inkling2` experts apply (`fake_quantize`), step for step in f32:
///
/// * the row's encode scale `enc = min(1536 / amax, FLT_MAX)`, its decode `dec = 1 / enc` and the
///   output's outer scale `outer = amax * (1 / 1536)`;
/// * per 16-element block of maximum `bmax`, the two candidate E4M3 scales
///   `s6 = e4m3(min(bmax * (enc * (1 / 6)), 448))` and `s4 = e4m3(min(bmax * (enc / 4), 448))`;
/// * each element's E2M1 code `r = e2m1(x * min(1 / (s * dec), FLT_MAX))` (nearest, ties even,
///   saturating at 6), its reconstruction `r * s` and its error `|r * s * outer - x|`;
/// * the /4 candidate when its summed error is strictly below the /6 one's (ties keep /6). The
///   sum is the adjacent pairwise tree over the block, the order the device's butterfly takes.
///
/// The written value is `r * s * outer`: the release applies `outer` to the GEMM's output row, and
/// the base applies it to the GEMM's input instead (a reassociation of a per-row scale). `amax` is
/// the row's full maximum, which a rank holding a run of the row takes from the whole group.
///
/// # Errors
/// [QuantError::TileWidth] when the row is not whole blocks.
pub fn four_over_six_row(row: &mut [f32], amax: f32) -> Result<(), QuantError> {
    if !row.len().is_multiple_of(FOUR_OVER_SIX_BLOCK) {
        return Err(QuantError::TileWidth {
            elements: row.len(),
            tile: FOUR_OVER_SIX_BLOCK,
        });
    }
    let enc = (FOUR_OVER_SIX_GLOBAL / amax).min(f32::MAX);
    let dec = 1.0 / enc;
    let outer = amax * (1.0 / FOUR_OVER_SIX_GLOBAL);
    let candidate = |bmax: f32, factor: f32| -> f32 {
        f8e4m3_to_f32(e4m3_encode((bmax * (enc * factor)).min(FP8_E4M3_MAX)))
    };
    let mut block_values = [[0.0f32; FOUR_OVER_SIX_BLOCK]; 2];
    let mut errors = [[0.0f32; FOUR_OVER_SIX_BLOCK]; 2];
    for block in row.as_chunks_mut::<FOUR_OVER_SIX_BLOCK>().0 {
        let bmax = row_amax(block);
        let scales = [candidate(bmax, 1.0 / 6.0), candidate(bmax, 0.25)];
        for (choice, &scale) in scales.iter().enumerate() {
            let inverse = (1.0 / (scale * dec)).min(f32::MAX);
            for (lane, &value) in block.iter().enumerate() {
                let reconstructed = f4e2m1_to_f32(f4e2m1_encode(value * inverse)) * scale;
                let output = reconstructed * outer;
                block_values[choice][lane] = output;
                errors[choice][lane] = (output - value).abs();
            }
        }
        let [six, four] = errors.map(|mut lanes| {
            let mut stride = 1;
            while stride < FOUR_OVER_SIX_BLOCK {
                for lane in (0..FOUR_OVER_SIX_BLOCK).step_by(2 * stride) {
                    lanes[lane] += lanes[lane + stride];
                }
                stride *= 2;
            }
            lanes[0]
        });
        block.copy_from_slice(&block_values[usize::from(four < six)]);
    }
    Ok(())
}

/// Replaces `row` with its MXFP8 fake quantization (Inkling-2-Small's released
/// `required_activation_quantization` for its MXFP8 experts: `block_size = 32`,
/// `format = mxfp8_e4m3`, `scale_dtype = ue8m0`, `rounding = nearest`), SGLang's `_mxfp8_block`:
/// per 32-element block of maximum `amax`, the ue8m0 exponent is the ceiling of `amax / 448`'s
/// (`(bits + 0x7FFFFF) & 0x7F800000`, at most 254), each element `e4m3(clamp(x / scale, +-448))`
/// and the written value that code times the scale, exact in BF16.
///
/// # Errors
/// [QuantError::TileWidth] when the row is not whole blocks.
pub fn mxfp8_activation_row(row: &mut [f32]) -> Result<(), QuantError> {
    if !row.len().is_multiple_of(MXFP8_ACTIVATION_BLOCK) {
        return Err(QuantError::TileWidth {
            elements: row.len(),
            tile: MXFP8_ACTIVATION_BLOCK,
        });
    }
    for block in row.as_chunks_mut::<MXFP8_ACTIVATION_BLOCK>().0 {
        let raw = row_amax(block) / FP8_E4M3_MAX;
        let exponent = ((raw.to_bits().wrapping_add(0x007F_FFFF) & 0x7F80_0000) >> 23).min(254);
        let scale = mxfp8_activation_scale(exponent);
        for value in block.iter_mut() {
            let code = e4m3_encode((*value / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX));
            *value = f8e4m3_to_f32(code) * scale;
        }
    }
    Ok(())
}

/// Replaces `row` with ModelOpt's static NVFP4 activation fake quantization (the W4A4 recipe of
/// the Qwen3.8 NVFP4 release: `input_activations` `num_bits = 4`, `type = float`, `group_size =
/// 16`, `dynamic = false`) under one projection's calibrated `input_scale`, step for step in f32:
/// per 16-element block of maximum `amax`, the block scale `s = e4m3(min(amax / (6 *
/// input_scale), 448))` and the step `s * input_scale`; each element is `e2m1(x / step) * step`
/// (nearest, ties even, saturating at 6), and a block whose step is zero reads zero
/// (scripts/modelopt_stream.py `fake_quant_nvfp4_activation`).
///
/// # Errors
/// [QuantError::TileWidth] when the row is not whole blocks.
pub fn nvfp4_static_row(row: &mut [f32], input_scale: f32) -> Result<(), QuantError> {
    if !row.len().is_multiple_of(FOUR_OVER_SIX_BLOCK) {
        return Err(QuantError::TileWidth {
            elements: row.len(),
            tile: FOUR_OVER_SIX_BLOCK,
        });
    }
    for block in row.as_chunks_mut::<FOUR_OVER_SIX_BLOCK>().0 {
        let wanted = row_amax(block) / (6.0 * input_scale);
        let step = f8e4m3_to_f32(e4m3_encode(wanted.min(FP8_E4M3_MAX))) * input_scale;
        for value in block.iter_mut() {
            *value = if step > 0.0 {
                f4e2m1_to_f32(f4e2m1_encode(*value / step)) * step
            } else {
                0.0
            };
        }
    }
    Ok(())
}

/// `2^(exponent - 127)` as an f32, the subnormal `2^-127` at exponent 0.
fn mxfp8_activation_scale(exponent: u32) -> f32 {
    if exponent == 0 {
        f32::from_bits(0x0040_0000)
    } else {
        f32::from_bits(exponent << 23)
    }
}

#[cfg(test)]
mod tests {
    /// The four-over-six rule takes /4 when its summed error is smaller and /6 on a tie: a block
    /// of maximum 3 under a row maximum of 3 has the candidates 256 and 384 (exact in E4M3), so
    /// 2.5 reads 4 (2 after the outer scale, error 0.5) under /6 and 3 (2.25, error 0.25) under /4.
    #[test]
    fn four_over_six_takes_the_smaller_summed_error_and_six_on_a_tie() {
        let mut row = [0.0f32; 16];
        row[0] = 3.0;
        row[1] = 2.5;
        four_over_six_row(&mut row, 3.0).expect("one block");
        assert_eq!(&row[..3], &[3.0, 2.25, 0.0]);
        let mut tied = [0.0f32; 16];
        tied[0] = 3.0;
        four_over_six_row(&mut tied, 3.0).expect("one block");
        assert_eq!(tied[0], 3.0);
        // Every output is an E2M1 value times an E4M3 scale times the row's outer scale.
        let mut wide: Vec<f32> = (0..64)
            .map(|i| ((i * 37 % 61) as f32 - 30.0) * 0.173)
            .collect();
        let amax = row_amax(&wide);
        let outer = amax * (1.0 / FOUR_OVER_SIX_GLOBAL);
        let before = wide.clone();
        four_over_six_row(&mut wide, amax).expect("whole blocks");
        for (value, input) in wide.iter().zip(&before) {
            let unscaled = value / outer;
            assert_eq!(bf16_round(unscaled), unscaled, "{input} -> {value}");
            assert!((value - input).abs() <= amax / 6.0, "{input} -> {value}");
        }
        assert!(four_over_six_row(&mut [0.0; 8], 1.0).is_err());
    }

    /// The static NVFP4 rule divides each block by its E4M3 scale times the calibrated input
    /// scale: under input scale 1/6 a block of maximum 3 takes scale 3 and step 0.5, so 1.3 reads
    /// 1.5 (code 3), -0.1 reads zero (-0.2 is under the 0.25 tie), 0.2 reads 0.25 (code 0.5), and
    /// a zero block stays zero.
    #[test]
    fn nvfp4_static_steps_by_the_block_scale_times_the_input_scale() {
        let mut row = [0.0f32; 32];
        row[0] = 3.0;
        row[1] = 1.3;
        row[2] = -0.1;
        row[3] = 0.2;
        nvfp4_static_row(&mut row, 1.0 / 6.0).expect("two blocks");
        let step = f8e4m3_to_f32(e4m3_encode(3.0 / (6.0 * (1.0 / 6.0)))) * (1.0 / 6.0);
        assert_eq!(step, 0.5);
        assert_eq!(&row[..4], &[3.0, 1.5, 0.0, 0.25]);
        assert!(row[16..].iter().all(|value| *value == 0.0));
        assert!(nvfp4_static_row(&mut [0.0; 8], 1.0).is_err());
    }

    /// The MXFP8 rule's scale is the ceiled power of two over amax / 448: a block whose maximum
    /// is 448 keeps scale 1 and reads each element's E4M3 code, and every output is exact in BF16.
    #[test]
    fn mxfp8_activations_ceil_the_scale_and_round_each_element_to_e4m3() {
        let mut block: Vec<f32> = (0..32).map(|i| i as f32 * 13.3 - 9.7).collect();
        block[5] = 448.0;
        let expected: Vec<f32> = block
            .iter()
            .map(|value| f8e4m3_to_f32(e4m3_encode(*value)))
            .collect();
        mxfp8_activation_row(&mut block).expect("one block");
        assert_eq!(block, expected);
        let mut small: Vec<f32> = (0..32).map(|i| (i as f32 - 15.0) * 1.0e-3).collect();
        let before = small.clone();
        mxfp8_activation_row(&mut small).expect("one block");
        // amax 0.016 / 448 ceils to 2^-14, so the codes step by at most 2^-14 * 32 near the top.
        for (value, input) in small.iter().zip(&before) {
            assert_eq!(bf16_round(*value), *value);
            assert!(
                (value - input).abs() <= 2.0f32.powi(-14) * 16.0,
                "{input} -> {value}"
            );
        }
        let mut zeros = [0.0f32; 32];
        mxfp8_activation_row(&mut zeros).expect("one block");
        assert_eq!(zeros, [0.0; 32]);
        assert!(mxfp8_activation_row(&mut [0.0; 16]).is_err());
    }

    use super::*;

    #[test]
    fn the_power_of_two_helper_covers_its_whole_domain() {
        // The three ends: the E8M0 minimum (subnormal in f32, and the reason this is not a shift of
        // the exponent field alone), the smallest normal, and the E8M0 maximum.
        assert_eq!(pow2(-127).to_bits(), 0x0040_0000);
        assert_eq!(pow2(-126), f32::MIN_POSITIVE);
        assert_eq!(pow2(-1), 0.5);
        assert_eq!(pow2(0), 1.0);
        assert_eq!(pow2(127).to_bits(), 0x7F00_0000);
        for exponent in -127..=127 {
            let value = pow2(exponent);
            assert!(
                value.is_finite() && value > 0.0,
                "2^{exponent} came out as {value}"
            );
        }
    }

    #[test]
    fn parallel_decoding_is_bit_identical_to_the_serial_decoding() {
        // Past DECODE_CHUNK so the threaded arm is taken, and every code appears: NaN codes, both
        // E2M1 nibbles, BF16 and F32 words.
        let elements = 40_000;
        let codes: Vec<u8> = (0..elements as u32)
            .map(|index| (index.wrapping_mul(37) & 0xFF) as u8)
            .collect();
        let run = |threads: usize| {
            crate::parallel::with_reference_threads(threads, || {
                (
                    decode_f8e4m3(&codes),
                    decode_f8e8m0(&codes),
                    decode_f4e2m1(&codes[..elements / 2], elements).expect("fp4"),
                    decode_bf16(&codes).expect("bf16"),
                    decode_f32(&codes).expect("f32"),
                )
            })
        };
        let serial = run(1);
        let parallel = run(4);
        let bits = |values: &[f32]| {
            values
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        };
        assert_eq!(bits(&serial.0), bits(&parallel.0));
        assert_eq!(bits(&serial.1), bits(&parallel.1));
        assert_eq!(bits(&serial.2), bits(&parallel.2));
        assert_eq!(bits(&serial.3), bits(&parallel.3));
        assert_eq!(bits(&serial.4), bits(&parallel.4));
        // F16 is declared for completeness but the reference decoder deliberately refuses it, and
        // the threaded path does not change that: the test covers every format the decoder accepts.
        assert!(matches!(
            decode(DType::F16, &codes, elements),
            Err(QuantError::Unsupported { dtype: DType::F16 })
        ));
    }
    /// The bit-arithmetic encoder must give the bisection's exact answer: on the values that sit on
    /// a rounding boundary, on every one of the 127 finite codes and its neighbours, and on a
    /// deterministic sweep of the f32 bit space.
    #[test]
    fn the_bit_encoder_matches_the_bisection_encoder() {
        let mut values: Vec<f32> = vec![
            0.0,
            -0.0,
            1.0,
            -1.0,
            448.0,
            -448.0,
            464.0,
            448.5,
            512.0,
            0.000_976_562_5,
            0.000_976_562_4,
            0.000_976_562_6,
            2.0f32.powi(-9),
            7.0 * 2.0f32.powi(-9),
            7.5 * 2.0f32.powi(-9),
            2.0f32.powi(-6),
            1.0 + 2.0f32.powi(-4),
            1.0 + 3.0 * 2.0f32.powi(-4),
            1.0 - 2.0f32.powi(-5),
            f32::MIN_POSITIVE,
            f32::MAX,
            -f32::MAX,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(0x7fc0_0001),
            f32::from_bits(0xffc0_1234),
            f32::from_bits(0x0000_0001),
        ];
        for code in 0..=0x7E {
            let value = f8e4m3_to_f32(code);
            values.push(value);
            values.push(-value);
            values.push(f32::from_bits(value.to_bits().wrapping_add(1)));
            values.push(f32::from_bits(value.to_bits().wrapping_sub(1)));
        }
        let mut state = 0x243f_6a88_85a3_08d3u64;
        for _ in 0..200_000 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            values.push(f32::from_bits(state as u32));
        }
        for (index, value) in values.iter().enumerate() {
            assert_eq!(
                e4m3_encode_bits(*value),
                e4m3_encode(*value),
                "value {index} ({value:?}, {:#010x})",
                value.to_bits()
            );
        }
    }

    /// The shipped activation quantiser is the bisection reference, byte for byte.
    ///
    /// The encoder inside it is now the bit conversion; this keeps [e4m3_encode]'s bisection as the
    /// oracle and compares the whole quantiser - block scale, decode, divide, clamp, code - against a
    /// reference implementation of the same rule that calls the bisection.
    #[test]
    fn the_activation_quantiser_is_the_bisection_reference() {
        fn reference(values: &[f32]) -> (Vec<u8>, Vec<u8>) {
            let mut codes = Vec::with_capacity(values.len());
            let mut scales = Vec::with_capacity(values.len() / SCALE_BLOCK);
            for block in values.as_chunks::<SCALE_BLOCK>().0 {
                let code = block_scale_code(block, FP8_MAX_INV, ACTIVATION_AMAX_FLOOR);
                scales.push(code);
                let scale = f8e8m0_to_f32(code);
                for &value in block {
                    codes.push(e4m3_encode(
                        (value / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX),
                    ));
                }
            }
            (codes, scales)
        }
        let mut rows: Vec<Vec<f32>> = Vec::new();
        // The shipped activation widths, a flat row, and one that saturates the top code.
        for width in [1280usize, 2048, 5120] {
            rows.push(
                (0..width)
                    .map(|index| ((index % 61) as f32 - 30.0) * 0.05)
                    .collect(),
            );
        }
        rows.push(vec![0.0; 5120]);
        rows.push(vec![448.0; 5120]);
        rows.push(vec![-1000.0; 5120]);
        rows.push(vec![f32::NAN; 64]);
        rows.push(
            (0..5120)
                .map(|index| match index % 7 {
                    0 => f32::INFINITY,
                    1 => f32::NEG_INFINITY,
                    2 => f32::from_bits(0x0000_0001),
                    3 => 0.0,
                    _ => (index as f32) * 0.000_976_562_5,
                })
                .collect(),
        );
        // A random sweep, one row per block offset so block edges move.
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        for round in 0..24 {
            let mut row = Vec::with_capacity(5120);
            for _ in 0..5120 {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                row.push((state >> 40) as f32 / 1024.0 - 0.5);
            }
            row.rotate_left(round * 32);
            rows.push(row);
        }
        for (index, values) in rows.iter().enumerate() {
            let shipped = quantize_activation_fp8(values).expect("quantise");
            let (codes, scales) = reference(values);
            assert_eq!(
                shipped.codes(),
                codes.as_slice(),
                "codes differ on row {index}"
            );
            assert_eq!(
                shipped.scales(),
                scales.as_slice(),
                "scales differ on row {index}"
            );
        }
    }

    /// The tile quantiser scales each tile by its own amax over 448, so the tile's largest element
    /// lands on the top code, and zero tiles stay zero.
    #[test]
    fn tile_scales_are_amax_over_448_and_zero_tiles_stay_zero() {
        let values = [
            1.0f32, -3.5, 0.25, 2.0, 0.0, 0.0, 0.0, 0.0, 7.0, -0.001, 0.5, 6.0,
        ];
        let (codes, scales) = quantize_activation_fp8_tiles(&values, 4).expect("quantise");
        assert_eq!(scales, vec![3.5 / 448.0, 0.0, 7.0 / 448.0]);
        assert_eq!(f8e4m3_to_f32(codes[1]), -448.0);
        assert_eq!(f8e4m3_to_f32(codes[8]), 448.0);
        assert_eq!(&codes[4..8], &[0, 0, 0, 0]);
        for (index, &value) in values.iter().enumerate() {
            let scale = scales[index / 4];
            let expected = if scale == 0.0 {
                0
            } else {
                e4m3_encode((value / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX))
            };
            assert_eq!(codes[index], expected, "element {index}");
        }
        let dequantized = dequantized_activation_fp8_tiles(&values, 4).expect("dequantise");
        for (index, value) in dequantized.iter().enumerate() {
            assert_eq!(*value, f8e4m3_to_f32(codes[index]) * scales[index / 4]);
        }
        assert_eq!(dequantized[1], -3.5);
        assert!(matches!(
            quantize_activation_fp8_tiles(&values, 5),
            Err(QuantError::TileWidth {
                elements: 12,
                tile: 5
            })
        ));
        assert!(quantize_activation_fp8_tiles(&values, 0).is_err());
    }

    /// The weight tile quantiser scales each 128 x 128 tile over every row it holds, a short last
    /// band over the rows left, and leaves an all-zero tile at zero codes and a zero scale.
    #[test]
    fn weight_tiles_scale_over_their_rows_and_columns() {
        let (rows, columns) = (130usize, 256usize);
        let mut values: Vec<f32> = (0..rows * columns)
            .map(|index| ((index * 7919) % 2003) as f32 / 1001.0 - 1.0)
            .collect();
        values[5 * columns + 3] = -9.0;
        values[129 * columns + 200] = 2.5;
        for row in 128..rows {
            values[row * columns..row * columns + 128].fill(0.0);
        }
        let (codes, scales) = quantize_weight_fp8_tiles(&values, rows, columns).expect("quantise");
        assert_eq!(scales.len(), 4);
        assert_eq!(scales[0], 9.0 * (1.0 / FP8_E4M3_MAX));
        assert_eq!(scales[2], 0.0);
        assert_eq!(scales[3], 2.5 * (1.0 / FP8_E4M3_MAX));
        assert_eq!(f8e4m3_to_f32(codes[5 * columns + 3]), -448.0);
        for (index, &value) in values.iter().enumerate() {
            let scale = scales[(index / columns / 128) * 2 + (index % columns) / 128];
            let expected = if scale == 0.0 {
                0
            } else {
                e4m3_encode((value / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX))
            };
            assert_eq!(codes[index], expected, "element {index}");
        }
        assert!(matches!(
            quantize_weight_fp8_tiles(&values[..rows * 100], rows, 100),
            Err(QuantError::TileWidth { .. })
        ));
        assert!(matches!(
            quantize_weight_fp8_tiles(&values[1..], rows, columns),
            Err(QuantError::Width { .. })
        ));
    }

    /// Every f32 bit pattern, against the bisection. The encoder is a pure function of the bits, so
    /// this is the whole proof for it; run it in release:
    ///   cargo test --release -p sparkflash-engine --lib every_f32 -- --ignored --nocapture
    #[test]
    #[ignore = "exhaustive over 2^32 bit patterns: run in release"]
    fn every_f32_bit_pattern_encodes_to_the_bisections_code() {
        let mut mismatches = 0usize;
        for bits in 0..=u32::MAX {
            let value = f32::from_bits(bits);
            if e4m3_encode_bits(value) != e4m3_encode(value) {
                mismatches += 1;
                assert!(
                    mismatches <= 8,
                    "more than eight mismatches; first at {bits:#010x}"
                );
            }
        }
        assert_eq!(mismatches, 0);
        println!("every one of the 2^32 f32 bit patterns encodes identically");
    }

    /// The fused narrowed quantiser must produce the two-step path's bytes: BF16-narrow the row, then
    /// run the shipped quantiser. Checked on the shipped activation widths (the query path's 1280,
    /// the attention output's 2048, the projections' 5120) and on the value edges.
    #[test]
    fn the_narrowed_quantiser_matches_the_two_step_path() {
        let mut state = 0x1319_8a2e_0370_7344u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 40) as f32 / 1024.0 - 0.5
        };
        let edges: [f32; 16] = [
            0.0,
            -0.0,
            1.0,
            1.0 + 2.0f32.powi(-9),
            1.0 + 2.0f32.powi(-4),
            -1.0 - 2.0f32.powi(-4),
            448.0,
            f32::MAX,
            -f32::MAX,
            f32::MIN_POSITIVE,
            f32::from_bits(0x0000_0001),
            f32::from_bits(0x7fc0_0001),
            f32::from_bits(0xffc0_1234),
            f32::INFINITY,
            f32::NEG_INFINITY,
            2.0f32.powi(-9),
        ];
        for count in [32usize, 64, 96, 1280, 2048, 5120] {
            for fill in 0..3 {
                let mut values: Vec<f32> = (0..count).map(|_| next()).collect();
                if fill == 1 {
                    for (index, value) in values.iter_mut().enumerate() {
                        *value = edges[index % edges.len()];
                    }
                }
                if fill == 2 {
                    // One whole block of NaNs (scale becomes NaN), one of infinities, one of zeros.
                    for (index, value) in values.iter_mut().enumerate() {
                        *value = match (index / 32) % 3 {
                            0 => f32::from_bits(0x7fc0_0001),
                            1 => f32::INFINITY,
                            _ => 0.0,
                        };
                    }
                }
                let narrowed: Vec<f32> = values.iter().map(|value| bf16_round(*value)).collect();
                let expected = quantize_activation_fp8(&narrowed).expect("quantised");
                let actual = quantize_activation_fp8_narrowed(&values).expect("quantised");
                assert_eq!(
                    actual.codes(),
                    expected.codes(),
                    "codes differ at {count} values, fill {fill}"
                );
                assert_eq!(
                    actual.scales(),
                    expected.scales(),
                    "scales differ at {count} values, fill {fill}"
                );
            }
        }
        let error = quantize_activation_fp8_narrowed(&[1.0; 33]).expect_err("refused");
        assert!(matches!(error, QuantError::BlockSize { elements: 33 }));
    }
}
