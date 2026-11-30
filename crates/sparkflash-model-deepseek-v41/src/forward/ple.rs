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

//! The per-layer n-gram embedding (PLE) on the host walk (doc 09 P1).
//!
//! A PLE layer adds its branch to the widened residual entering the block, before the block's
//! first hyper mix, in f32: the layer's place among the PLE layers seeds its hash, the hash names
//! one table row a head, the rows (FP8 E4M3 times the table's one scale, unrounded) concatenate
//! into the embedding, and [sparkflash_weights::ple::ple_branch] writes the gated, convolved row.
//! The arithmetic is the shared body's; this module reads the weights and pages the table.
//!
//! The stored hash constants (`multipliers`, `head_offsets`, `head_sizes`) are compared with the
//! derived ones on every pass, and a checkpoint whose constants differ is refused by name: the
//! derived hash would read other rows than the producer's.

use std::collections::{BTreeMap, BTreeSet};

use sparkflash_weights::ple::{PleBranch, PleHash, layer_multipliers, ple_branch_rounded};

use crate::config::{ModelConfig, PleStack};
use crate::dtype::DType;
use crate::linalg::{self, EngineError};
use crate::tensor::PLE_TENSORS;
use crate::weights::WeightSource;

/// The stack's PLE when `layer` carries one: the stack and the layer's place among PLE layers.
#[must_use]
pub fn ple_layer(config: &ModelConfig, layer: usize) -> Option<(&PleStack, usize)> {
    let ple = config.ple.as_ref()?;
    let place = ple.layers.iter().position(|&l| l == layer)?;
    Some((ple, place))
}

/// The hash of PLE layer `place`.
#[must_use]
pub fn layer_hash(config: &ModelConfig, ple: &PleStack, place: usize) -> PleHash {
    PleHash {
        ngram_size: ple.ngram_size,
        eos: ple.eos,
        multipliers: layer_multipliers(config.vocab_size, ple.ngram_size, place, ple.seed),
        layout: ple.layout(),
    }
}

/// The layer's PLE pass over the chunk: `hidden` is `[seqlen][hc][dim]`, `history` the whole
/// token sequence so far (the chunk at its end, from `start_pos`), and `conv` the layer's
/// convolution history, left holding the chunk's last frames.
///
/// # Errors
/// A weight is missing or not the plan's shape and dtype, the stored hash constants differ from
/// the derived ones, a stack without zero-centred norms (the branch's norms are the producer's
/// zero-centred RMSNorm), or a table read fails.
#[allow(clippy::too_many_arguments)]
pub fn ple_forward(
    config: &ModelConfig,
    layer: usize,
    hidden: &mut [f32],
    history: &[u32],
    start_pos: usize,
    conv: &mut Vec<Vec<f32>>,
    source: &dyn WeightSource,
    limit: usize,
) -> Result<bool, EngineError> {
    let Some((ple, place)) = ple_layer(config, layer) else {
        return Ok(false);
    };
    let what = || format!("layer {layer} PLE");
    if !config.stated().zero_centred {
        return Err(EngineError::Shape {
            what: what(),
            detail: "the PLE's norms are the producer's zero-centred RMSNorm, and the layout states plain gains (rms_norm.weight); the base runs no PLE over plain gains".to_owned(),
        });
    }
    let (hc, dim) = (config.hc_mult, config.dim);
    let width = hc * dim;
    let seqlen = history.len().saturating_sub(start_pos);
    if hidden.len() != seqlen * width {
        return Err(EngineError::Shape {
            what: what(),
            detail: format!(
                "expected {seqlen} widened rows of {width}, got {} values",
                hidden.len()
            ),
        });
    }
    let prefix = format!("layers.{layer}");
    let hash = layer_hash(config, ple, place);
    check_constants(&prefix, &hash, source)?;
    let rows = hash.rows(history, start_pos);
    let mut embeddings = lookup(&prefix, ple, &rows, source, limit)?;
    // On a stated BF16 stream the table's rows are the module's BF16 weights, the dequantised
    // code rounded once (doc 09 N3); the f32 reference keeps them unrounded.
    let round = super::stated::stream_round(config);
    if config.stated().bf16_stream {
        super::stated::round_bf16(&mut embeddings);
    }
    let read = |name: &str| linalg::decode_by_name(source, &format!("{prefix}.{name}"), limit);
    let names = PLE_TENSORS;
    let (key_proj, value_proj) = (read(names.key_proj)?, read(names.value_proj)?);
    let (norm_key, norm_query, norm_conv) = (
        read(names.norm_key)?,
        read(names.norm_query)?,
        read(names.norm_conv)?,
    );
    let kernel = read(names.conv)?;
    for (name, values, expected) in [
        (names.key_proj, &key_proj, width * ple.embed_dim),
        (names.value_proj, &value_proj, dim * ple.embed_dim),
        (names.norm_key, &norm_key, width),
        (names.norm_query, &norm_query, width),
        (names.norm_conv, &norm_conv, width),
        (names.conv, &kernel, width * ple.conv_kernel),
    ] {
        if values.len() != expected {
            return Err(EngineError::Shape {
                what: format!("{prefix}.{name}"),
                detail: format!("expected {expected} values, got {}", values.len()),
            });
        }
    }
    let branch = PleBranch {
        key_proj: &key_proj,
        value_proj: &value_proj,
        norm_key: &norm_key,
        norm_query: &norm_query,
        norm_conv: &norm_conv,
        conv: &kernel,
        streams: hc,
        dim,
        taps: ple.conv_kernel,
        dilation: ple.ngram_size,
        eps: config.norm_eps as f32,
    };
    let added = ple_branch_rounded(&branch, hidden, &embeddings, conv, round);
    for (value, addition) in hidden.iter_mut().zip(added) {
        *value = round(*value + addition);
    }
    Ok(true)
}

/// What a paged reader of PLE layer `layer`'s table needs: the layer's hash, its stored constants
/// checked against the derived ones, and the table's one scale. None when the layer carries no
/// PLE. The device's reader (the shared Engram serving path) hashes and decodes with these, so a
/// device row reads and widens the bytes the host walk's does.
///
/// # Errors
/// The stored constants differ from the derived ones, or the scale is missing or not one value.
pub fn table_hash(
    config: &ModelConfig,
    layer: usize,
    source: &dyn WeightSource,
    limit: usize,
) -> Result<Option<(PleHash, f32)>, EngineError> {
    let Some((ple, place)) = ple_layer(config, layer) else {
        return Ok(None);
    };
    let prefix = format!("layers.{layer}");
    let hash = layer_hash(config, ple, place);
    check_constants(&prefix, &hash, source)?;
    Ok(Some((hash, table_scale(&prefix, source, limit)?)))
}

/// A paged reader's view of one PLE layer's table ([table_hash]'s, with the stack's geometry):
/// its layer, hash and scale, a row's width and the rows each of its `shards` holds.
#[derive(Debug, Clone)]
pub struct TableRead {
    /// The layer the table belongs to.
    pub layer: usize,
    /// The layer's hash.
    pub hash: PleHash,
    /// The table's one scale.
    pub scale: f32,
    /// A row's width.
    pub head_dim: usize,
    /// The rows each shard holds.
    pub shard_rows: u64,
    /// The table's shards.
    pub shards: usize,
}

/// Every PLE layer's [TableRead], in the stack's order; none without a PLE stack.
///
/// # Errors
/// As [table_hash], or a stated PLE layer whose table carries none.
pub fn table_reads(
    config: &ModelConfig,
    source: &dyn WeightSource,
    limit: usize,
) -> Result<Vec<TableRead>, EngineError> {
    let Some(stack) = config.ple.as_ref() else {
        return Ok(Vec::new());
    };
    stack
        .layers
        .iter()
        .map(|&layer| {
            let (hash, scale) =
                table_hash(config, layer, source, limit)?.ok_or_else(|| EngineError::Shape {
                    what: format!("layers.{layer}"),
                    detail: "the PLE stack states the layer, and it carries no PLE".to_owned(),
                })?;
            Ok(TableRead {
                layer,
                hash,
                scale,
                head_dim: stack.head_dim(),
                shard_rows: stack.shard_rows() as u64,
                shards: stack.shards,
            })
        })
        .collect()
}

/// The table's one scale.
fn table_scale(prefix: &str, source: &dyn WeightSource, limit: usize) -> Result<f32, EngineError> {
    let name = format!("{prefix}.{}", PLE_TENSORS.table_scale);
    let scale = linalg::decode_by_name(source, &name, limit)?;
    let [scale] = scale[..] else {
        return Err(EngineError::Shape {
            what: name,
            detail: format!("the table's scale is one value, got {}", scale.len()),
        });
    };
    Ok(scale)
}

/// Refuses a checkpoint whose stored multipliers or bucket layout differ from the derived hash.
fn check_constants(
    prefix: &str,
    hash: &PleHash,
    source: &dyn WeightSource,
) -> Result<(), EngineError> {
    let names = PLE_TENSORS;
    let integers = |name: &str| -> Result<Vec<u64>, EngineError> {
        let full = format!("{prefix}.{name}");
        let spec = source
            .spec(&full)
            .map_err(|_| EngineError::Missing { name: full.clone() })?;
        if spec.dtype != DType::I64 {
            return Err(EngineError::Shape {
                what: full,
                detail: format!("the hash constants are stored I64, not {:?}", spec.dtype),
            });
        }
        let bytes = source.read(&full)?;
        Ok(bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|word| u64::from_le_bytes(*word))
            .collect())
    };
    let derived_offsets: Vec<u64> = hash.layout.heads.iter().map(|head| head.offset).collect();
    let derived_sizes: Vec<u64> = hash
        .layout
        .heads
        .iter()
        .map(|head| head.vocab_size)
        .collect();
    for (name, derived) in [
        (names.multipliers, &hash.multipliers),
        (names.head_offsets, &derived_offsets),
        (names.head_sizes, &derived_sizes),
    ] {
        let stored = integers(name)?;
        if &stored != derived {
            return Err(EngineError::Shape {
                what: format!("{prefix}.{name}"),
                detail: format!(
                    "the checkpoint stores {stored:?} and the hash derives {derived:?}; the derived hash would read other rows than the producer's"
                ),
            });
        }
    }
    Ok(())
}

/// Each position's embedding: its heads' rows, decoded as FP8 E4M3 times the table's scale and
/// concatenated in head order. Only the rows the chunk names are read when the source pages.
fn lookup(
    prefix: &str,
    ple: &PleStack,
    rows: &[Vec<u64>],
    source: &dyn WeightSource,
    limit: usize,
) -> Result<Vec<f32>, EngineError> {
    let names = PLE_TENSORS;
    let scale = table_scale(prefix, source, limit)?;
    let head_dim = ple.head_dim();
    let shard_rows = ple.shard_rows() as u64;
    let mut wanted: BTreeMap<usize, BTreeSet<u64>> = BTreeMap::new();
    for row in rows.iter().flatten() {
        let shard = usize::try_from(row / shard_rows).unwrap_or(usize::MAX);
        if shard >= ple.shards {
            return Err(EngineError::Shape {
                what: format!("{prefix} PLE table"),
                detail: format!(
                    "row {row} is past the {} shards of {shard_rows} rows",
                    ple.shards
                ),
            });
        }
        wanted.entry(shard).or_default().insert(row % shard_rows);
    }
    let mut decoded: BTreeMap<u64, Vec<f32>> = BTreeMap::new();
    for (shard, locals) in wanted {
        let name = format!("{prefix}.{}", names.shard(shard));
        let spec = source
            .spec(&name)
            .map_err(|_| EngineError::Missing { name: name.clone() })?;
        if spec.dtype != DType::F8E4M3 {
            return Err(EngineError::Shape {
                what: name,
                detail: format!("the PLE table is stored F8E4M3, not {:?}", spec.dtype),
            });
        }
        let ranges: Vec<(u64, usize)> = locals
            .iter()
            .map(|&local| (local * head_dim as u64, head_dim))
            .collect();
        let bytes = match source.read_ranges_paged(&name, &ranges) {
            Some(read) => read?,
            None => {
                let elements = spec.elements();
                if elements > limit as u128 {
                    return Err(EngineError::TooLarge {
                        name,
                        elements: usize::try_from(elements).unwrap_or(usize::MAX),
                        limit,
                    });
                }
                let whole = source.read(&name)?;
                let mut out = Vec::with_capacity(ranges.len() * head_dim);
                for &(offset, len) in &ranges {
                    let start = offset as usize;
                    let slice =
                        whole
                            .get(start..start + len)
                            .ok_or_else(|| EngineError::Shape {
                                what: name.clone(),
                                detail: format!("row at byte {start} is past the shard"),
                            })?;
                    out.extend_from_slice(slice);
                }
                out
            }
        };
        if bytes.len() != ranges.len() * head_dim {
            return Err(EngineError::Shape {
                what: name,
                detail: format!(
                    "read {} bytes for {} rows of {head_dim}",
                    bytes.len(),
                    ranges.len()
                ),
            });
        }
        for (local, row) in locals.iter().zip(bytes.chunks_exact(head_dim)) {
            let values = sparkflash_weights::nvfp4::dequantize_fp8(row, scale, head_dim).map_err(
                |error| EngineError::Shape {
                    what: name.clone(),
                    detail: error.to_string(),
                },
            )?;
            decoded.insert(shard as u64 * shard_rows + local, values);
        }
    }
    let mut out = Vec::with_capacity(rows.len() * ple.embed_dim);
    for position in rows {
        for row in position {
            out.extend_from_slice(&decoded[row]);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::StatedWiring;
    use crate::tensor::{TensorPlan, TensorSpec};
    use crate::weights::WeightError;
    use sparkflash_weights::ple::ple_branch;

    /// A tiny stack with one PLE layer: bigrams and trigrams, two heads an order, embeddings of
    /// eight, three taps, four shards.
    pub(crate) fn ple_tiny() -> ModelConfig {
        let mut config = ModelConfig::tiny();
        config.ple = Some(PleStack {
            layers: vec![1],
            embed_dim: 8,
            conv_kernel: 3,
            ngram_size: 3,
            heads_per_ngram: 2,
            vocab_base: 11,
            vocab_multiple: 1,
            shards: 4,
            seed: 1234,
            eos: 2,
        });
        config.wiring = Some(StatedWiring {
            zero_centred: true,
            ..StatedWiring::default()
        });
        config
    }

    /// Finite PLE weights over any inner source: small values from a counter, the true hash
    /// constants, and an FP8 table whose rows are distinct.
    pub(crate) struct WithPle<S> {
        pub(crate) inner: S,
        pub(crate) tensors: BTreeMap<String, (TensorSpec, Vec<u8>)>,
        pub(crate) paged: bool,
    }

    impl<S: WeightSource> WithPle<S> {
        pub(crate) fn new(config: &ModelConfig, inner: S, paged: bool) -> Self {
            let plan = TensorPlan::language_model(config);
            let mut tensors = BTreeMap::new();
            let ple = config.ple.as_ref().unwrap();
            for (place, &layer) in ple.layers.iter().enumerate() {
                let hash = layer_hash(config, ple, place);
                let prefix = format!("layers.{layer}.ple.");
                for spec in plan
                    .specs()
                    .iter()
                    .filter(|spec| spec.name.starts_with(&prefix))
                {
                    let elements = spec.shape.iter().product::<usize>();
                    let salt = spec.name.len() as u32;
                    let bytes = match spec.dtype {
                        DType::BF16 => (0..elements)
                            .flat_map(|index| {
                                let step = ((index as u32 * 7 + salt) % 23) as f32;
                                let value = (step - 11.0) / 32.0;
                                let bits = (value.to_bits() >> 16) as u16;
                                bits.to_le_bytes()
                            })
                            .collect(),
                        DType::I64 => {
                            let values: Vec<u64> = if spec.name.ends_with("multipliers") {
                                hash.multipliers.clone()
                            } else if spec.name.ends_with("head_offsets") {
                                hash.layout.heads.iter().map(|head| head.offset).collect()
                            } else {
                                hash.layout
                                    .heads
                                    .iter()
                                    .map(|head| head.vocab_size)
                                    .collect()
                            };
                            values
                                .iter()
                                .flat_map(|value| value.to_le_bytes())
                                .collect()
                        }
                        DType::F8E4M3 => (0..elements)
                            .map(|index| {
                                // E4M3 codes 0x20..0x5f: finite, both signs.
                                let code = 0x20 + ((index * 13 + salt as usize) % 0x40) as u8;
                                if index % 3 == 0 { code | 0x80 } else { code }
                            })
                            .collect(),
                        other => panic!("{}: {other:?}", spec.name),
                    };
                    let bytes = if spec.name.ends_with("table.scale") {
                        // 0.5 as BF16.
                        0x3f00u16.to_le_bytes().to_vec()
                    } else {
                        bytes
                    };
                    tensors.insert(spec.name.clone(), (spec.clone(), bytes));
                }
            }
            Self {
                inner,
                tensors,
                paged,
            }
        }
    }

    impl<S: WeightSource> WeightSource for WithPle<S> {
        fn names(&self) -> Vec<String> {
            let mut names = self.inner.names();
            names.extend(self.tensors.keys().cloned());
            names
        }

        fn spec(&self, name: &str) -> Result<TensorSpec, WeightError> {
            match self.tensors.get(name) {
                Some((spec, _)) => Ok(spec.clone()),
                None => self.inner.spec(name),
            }
        }

        fn read(&self, name: &str) -> Result<Vec<u8>, WeightError> {
            match self.tensors.get(name) {
                Some(_) if self.paged && name.contains(".table.shard_") => {
                    Err(WeightError::Refused {
                        name: name.to_owned(),
                        detail: "the paged test source serves the table by range only".to_owned(),
                    })
                }
                Some((_, bytes)) => Ok(bytes.clone()),
                None => self.inner.read(name),
            }
        }

        fn read_ranges(
            &self,
            name: &str,
            ranges: &[(u64, usize)],
        ) -> Option<Result<Vec<u8>, WeightError>> {
            if !self.paged {
                return None;
            }
            let (_, table) = self.tensors.get(name)?;
            let mut out = Vec::new();
            for &(offset, len) in ranges {
                out.extend_from_slice(&table[offset as usize..offset as usize + len]);
            }
            Some(Ok(out))
        }
    }

    struct Empty;

    impl WeightSource for Empty {
        fn names(&self) -> Vec<String> {
            Vec::new()
        }

        fn spec(&self, name: &str) -> Result<TensorSpec, WeightError> {
            Err(WeightError::Missing {
                name: name.to_owned(),
            })
        }

        fn read(&self, name: &str) -> Result<Vec<u8>, WeightError> {
            Err(WeightError::Missing {
                name: name.to_owned(),
            })
        }
    }

    fn rows(config: &ModelConfig, count: usize) -> Vec<f32> {
        let width = config.hc_mult * config.dim;
        (0..count * width)
            .map(|index| ((index * 5 % 17) as f32 - 8.0) / 16.0)
            .collect()
    }

    fn bits(values: &[f32]) -> Vec<u32> {
        values.iter().map(|value| value.to_bits()).collect()
    }

    /// The pass is the shared body over the table's rows: an oracle written from the hash, the
    /// decoded rows and [ple_branch] gives the same bits, a paged source reads what a whole one
    /// does, and a prefill split anywhere (an EOS inside) equals the whole pass.
    #[test]
    fn a_ple_layer_adds_the_shared_branch_over_its_table_rows() {
        let config = ple_tiny();
        let ids = [5u32, 9, 2, 7, 7, 30, 1, 4];
        let width = config.hc_mult * config.dim;
        let input = rows(&config, ids.len());
        let run = |paged: bool, cuts: &[usize]| {
            let source = WithPle::new(&config, Empty, paged);
            let mut conv = Vec::new();
            let mut out = Vec::new();
            for pair in cuts.windows(2) {
                let mut hidden = input[pair[0] * width..pair[1] * width].to_vec();
                let wrote = ple_forward(
                    &config,
                    1,
                    &mut hidden,
                    &ids[..pair[1]],
                    pair[0],
                    &mut conv,
                    &source,
                    1 << 20,
                )
                .unwrap();
                assert!(wrote);
                out.extend(hidden);
            }
            out
        };
        let whole = run(false, &[0, ids.len()]);
        assert_eq!(bits(&whole), bits(&run(true, &[0, ids.len()])));
        assert_eq!(bits(&whole), bits(&run(true, &[0, 3, 4, 8])));
        assert_eq!(
            bits(&whole),
            bits(&run(false, &[0, 1, 2, 3, 4, 5, 6, 7, 8]))
        );
        assert_ne!(bits(&whole), bits(&input), "the branch writes");

        // The oracle: the hash's rows, decoded from the stored bytes, through the shared body.
        let source = WithPle::new(&config, Empty, false);
        let ple = config.ple.as_ref().unwrap();
        let hash = layer_hash(&config, ple, 0);
        let shard_rows = ple.shard_rows() as u64;
        let head_dim = ple.head_dim();
        let mut embeddings = Vec::new();
        for row in hash.rows(&ids, 0).iter().flatten() {
            let shard = source
                .read(&format!(
                    "layers.1.ple.table.shard_{}.weight",
                    row / shard_rows
                ))
                .unwrap();
            let local = (row % shard_rows) as usize * head_dim;
            embeddings.extend(
                sparkflash_weights::nvfp4::dequantize_fp8(
                    &shard[local..local + head_dim],
                    0.5,
                    head_dim,
                )
                .unwrap(),
            );
        }
        let read = |name: &str| {
            linalg::decode_by_name(&source, &format!("layers.1.{name}"), 1 << 20).unwrap()
        };
        let names = PLE_TENSORS;
        let weights = [
            read(names.key_proj),
            read(names.value_proj),
            read(names.norm_key),
            read(names.norm_query),
            read(names.norm_conv),
            read(names.conv),
        ];
        let branch = PleBranch {
            key_proj: &weights[0],
            value_proj: &weights[1],
            norm_key: &weights[2],
            norm_query: &weights[3],
            norm_conv: &weights[4],
            conv: &weights[5],
            streams: config.hc_mult,
            dim: config.dim,
            taps: 3,
            dilation: 3,
            eps: config.norm_eps as f32,
        };
        let added = ple_branch(&branch, &input, &embeddings, &mut Vec::new());
        let oracle: Vec<f32> = input.iter().zip(added).map(|(x, a)| x + a).collect();
        assert_eq!(bits(&whole), bits(&oracle));
    }

    /// A layer outside the stack's PLE layers writes nothing.
    #[test]
    fn a_layer_without_ple_is_untouched() {
        let config = ple_tiny();
        let source = WithPle::new(&config, Empty, false);
        let mut hidden = rows(&config, 2);
        let before = hidden.clone();
        let wrote = ple_forward(
            &config,
            0,
            &mut hidden,
            &[3, 4],
            0,
            &mut Vec::new(),
            &source,
            1 << 20,
        )
        .unwrap();
        assert!(!wrote);
        assert_eq!(bits(&hidden), bits(&before));
    }

    /// The stored constants are the checkpoint's statement of the hash: one that differs from the
    /// derived multipliers is refused by name, and so is a stack over plain gains.
    #[test]
    fn a_checkpoint_whose_hash_constants_differ_is_refused() {
        let config = ple_tiny();
        let mut source = WithPle::new(&config, Empty, false);
        let name = "layers.1.ple.multipliers".to_owned();
        source.tensors.get_mut(&name).unwrap().1[0] ^= 2;
        let mut hidden = rows(&config, 2);
        let error = ple_forward(
            &config,
            1,
            &mut hidden,
            &[3, 4],
            0,
            &mut Vec::new(),
            &source,
            1 << 20,
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("ple.multipliers") && error.contains("derives"),
            "{error}"
        );

        let plain = ModelConfig {
            wiring: None,
            ..ple_tiny()
        };
        let source = WithPle::new(&plain, Empty, false);
        let error = ple_forward(
            &plain,
            1,
            &mut hidden,
            &[3, 4],
            0,
            &mut Vec::new(),
            &source,
            1 << 20,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("zero-centred"), "{error}");
    }

    /// The whole walk runs the PLE before its layer: a prefill split anywhere equals the whole
    /// one and the decode step continues it, and the branch moves the logits.
    #[test]
    fn a_stack_with_a_ple_layer_prefills_in_any_chunks() {
        use crate::forward::{InferenceEngine, SequenceState};
        let config = ple_tiny();
        let engine = |config: &ModelConfig| {
            let plan = TensorPlan::language_model(config);
            let inner = crate::sequence_fixture::FiniteFp32Weights::from_plan(&plan, 9);
            let source: Box<dyn WeightSource> = if config.ple.is_some() {
                Box::new(WithPle::new(config, inner, true))
            } else {
                Box::new(inner)
            };
            InferenceEngine::new(config.clone(), source, 1 << 22).unwrap()
        };
        let prompt = [3u32, 17, 2, 42, 5, 99];
        let whole_engine = engine(&config);
        let mut whole = SequenceState::new(&config);
        let one = whole_engine.prefill(&mut whole, &prompt).unwrap();
        let split_engine = engine(&config);
        let mut split = SequenceState::new(&config);
        split_engine.prefill(&mut split, &prompt[..2]).unwrap();
        let two = split_engine.prefill(&mut split, &prompt[2..]).unwrap();
        assert_eq!(bits(&one.logits), bits(&two.logits));
        assert!(one.logits.iter().all(|value| value.is_finite()));
        let next = whole_engine.decode(&mut whole, 7).unwrap();
        let next_split = split_engine.decode(&mut split, 7).unwrap();
        assert_eq!(bits(&next.logits), bits(&next_split.logits));

        let without = ModelConfig {
            ple: None,
            ..config.clone()
        };
        let plain_engine = engine(&without);
        let mut plain = SequenceState::new(&without);
        let base = plain_engine.prefill(&mut plain, &prompt).unwrap();
        assert_ne!(
            bits(&base.logits),
            bits(&one.logits),
            "the branch moves the logits"
        );
    }
}
