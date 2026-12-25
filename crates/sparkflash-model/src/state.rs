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

//! A sequence's state as bytes, and somewhere outside the process to keep it.
//!
//! A serving engine holds each sequence's state in device memory: the rows every position
//! added (its attention keys and values, say) and whatever recurrent state it carries. A
//! [StateStore] keeps that state beyond the process, so a prompt whose beginning another
//! process (or this one, before a restart or an eviction) already forwarded takes its state up
//! there instead of forwarding it again.
//!
//! The engine and the store meet here because neither depends on the other: the engine reads
//! rows out of an arm's lane and hands them over as [STATE_PAGE_TOKENS]-position pages, the
//! store names each page by the ids before and in it and decides where the bytes go. A state is
//! complete once its pages and its tail are both held: the tail is the rows past the last whole
//! page and the recurrent state at the position, and it is written last, so a store never
//! answers a position whose pages are missing.
//!
//! A prompt may share a beginning with a recorded sequence and part from it before any state
//! was recorded: the same system prompt or document, then another question. Whole pages are
//! named by the ids before and in them, so the store holds the shared ones under the prompt's
//! own names, and the position they end at is a fork. An arm whose state is its rows alone
//! ([StateShape::rows_alone]) resumes there from the pages. Any other needs its recurrent state
//! at that position, which nobody kept, so the store names the fork ([Resumed::fork]) and the
//! engine hands a tail out as its prompt passes it, for the next prompt that parts at the same
//! place: exactly there when the engine ends a part of the prompt at the fork, or at the last
//! position before it where the prompt's own chunks end.
//!
//! An image's positions hold one placeholder id whatever the picture, so a state's positions are
//! named by [state_ids]: the ids, and in an image's place the image's own content. Whoever hands
//! a store ids, to write a state or to look one up, hands it these.
//!
//! Two rules bound what a store may do. It can only lose hits: a state it does not hold, or
//! cannot fetch, is a prompt forwarded from the start, never an error and never other bytes.
//! And nothing in a decode step waits on it: [StateStore::put_pages] and
//! [StateStore::put_tail] queue and return, and [StateStore::resume] is called by the thread
//! of the request that wants the state, before its prompt is handed to the engine.

use std::borrow::Cow;
use std::sync::{Arc, OnceLock};

use crate::vision::ImageSpan;

/// Positions in one page of a state. A page is named by a hash chained over the ids of every
/// page before it, so two prompts share exactly the pages of their common whole-page prefix.
pub const STATE_PAGE_TOKENS: usize = crate::telemetry::DEFAULT_KV_PAGE_TOKENS;

/// The bit that says a position's name is an image's and not a token's ([state_ids]): no
/// vocabulary has an id that reaches it.
const IMAGE_NAME: u32 = 1 << 31;

/// The ids a store names the state of `ids` by: `ids` themselves, with every position of each
/// image of `spans` (its delimiters too) named by the image's content. `ids` come back as they
/// are when no image starts in them, so a text state's names are its ids.
///
/// A position takes the word of the image's content key its place in the image picks, so any
/// eight positions in a row say the whole key and a state that ends inside an image is told from
/// another image's by the ones it holds. The key covers the canvas and its grid
/// ([ImageSpan::key]), so equal names are the same picture in the same place.
///
/// ```
/// use sparkflash_model::state::state_ids;
/// assert_eq!(state_ids(&[5, 6, 7], []).as_ref(), &[5, 6, 7]);
/// ```
#[must_use]
pub fn state_ids(ids: &[u32], spans: impl IntoIterator<Item = ImageSpan>) -> Cow<'_, [u32]> {
    let mut named = Cow::Borrowed(ids);
    for span in spans {
        let end = span.end().min(ids.len());
        if span.start >= end {
            continue;
        }
        let words = span.key.as_chunks::<4>().0;
        for (name, word) in named.to_mut()[span.start..end]
            .iter_mut()
            .zip(words.iter().cycle())
        {
            *name = IMAGE_NAME | u32::from_le_bytes(*word);
        }
    }
    named
}

/// What an arm's exported state looks like: enough for a store to size its pages and to tell
/// one arm's bytes from another's.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StateShape {
    /// The bytes one position's rows take, across every positional region.
    pub row_bytes: usize,
    /// The arm and the layout of its rows and recurrent state, spelled out. Two engines whose
    /// signatures differ never read each other's states.
    pub signature: String,
    /// Whether a position's rows are its whole state: the arm keeps no recurrent state, so
    /// its point is always empty and a store resumes it at any whole page it holds every page
    /// below.
    pub rows_alone: bool,
}

impl StateShape {
    /// The bytes of one whole page.
    #[must_use]
    pub const fn page_bytes(&self) -> usize {
        self.row_bytes * STATE_PAGE_TOKENS
    }
}

/// Which of a store's tiers a state is sent to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StateTier {
    /// Kept for a later process: a recording.
    Durable,
    /// Kept because this process ran out of room for it: a spill, wanted back soon.
    Fast,
}

/// A sequence's state at a position.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StateImage {
    /// The position: the ids `..position` of the prompt are the ones the state holds.
    pub position: usize,
    /// The whole pages, one after another: `position / STATE_PAGE_TOKENS` of them.
    pub pages: Vec<u8>,
    /// The rows past the last whole page: `position % STATE_PAGE_TOKENS` of them.
    pub partial: Vec<u8>,
    /// The recurrent state at the position, as the arm wrote it.
    pub point: Vec<u8>,
}

/// What a store answers a prompt with ([StateStore::resume]).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Resumed {
    /// The state of the longest beginning of the prompt the store holds whole.
    pub state: Option<StateImage>,
    /// A position past the state, a whole number of pages, below which the store holds every
    /// page of the prompt and at which it holds no state: another sequence shares the prompt
    /// that far. An engine that forwards the prompt hands its state out there
    /// ([StateStore::put_tail], the pages being held already), so the next prompt that parts
    /// from the others at the same place resumes from it.
    pub fork: Option<usize>,
}

impl Resumed {
    /// Nothing held and nowhere to fork.
    pub const NOTHING: Self = Self {
        state: None,
        fork: None,
    };
}

/// What a store is used for. Each use is asked for by name; none is implied by another.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StateUses {
    /// A prompt takes up a state the store holds.
    pub resume: bool,
    /// The end of each prompt is sent to the store once its request is over.
    pub record: bool,
    /// A sequence about to be given up for another is sent to the store first.
    pub spill: bool,
    /// A prompt that shares whole pages with a recorded sequence, and no state, leaves one
    /// where they end ([Resumed::fork]).
    pub fork: bool,
}

impl StateUses {
    /// Every use.
    pub const ALL: Self = Self {
        resume: true,
        record: true,
        spill: true,
        fork: true,
    };

    /// The uses a comma-separated list names: `resume`, `record`, `spill` and `fork`. Unset
    /// or empty is every use.
    ///
    /// ```
    /// use sparkflash_model::state::StateUses;
    /// assert_eq!(StateUses::parse(None), Ok(StateUses::ALL));
    /// let uses = StateUses::parse(Some("resume, record")).unwrap();
    /// assert!(uses.resume && uses.record && !uses.spill && !uses.fork);
    /// assert!(StateUses::parse(Some("resume,all")).is_err());
    /// ```
    ///
    /// # Errors
    /// A name that is not a use.
    pub fn parse(value: Option<&str>) -> Result<Self, String> {
        let Some(value) = value.map(str::trim).filter(|value| !value.is_empty()) else {
            return Ok(Self::ALL);
        };
        let mut uses = Self {
            resume: false,
            record: false,
            spill: false,
            fork: false,
        };
        for name in value.split(',').map(str::trim) {
            match name {
                "resume" => uses.resume = true,
                "record" => uses.record = true,
                "spill" => uses.spill = true,
                "fork" => uses.fork = true,
                other => {
                    return Err(format!(
                        "{other:?} is not a use of the pool: name any of resume, record, spill \
                         and fork, separated by commas"
                    ));
                }
            }
        }
        Ok(uses)
    }
}

/// Somewhere outside the process that keeps sequence states.
pub trait StateStore: Send + Sync {
    /// Fixes the shape of the states this process reads and writes. The engine calls it once,
    /// before any other method, with its arm's shape.
    ///
    /// # Errors
    /// A shape the store cannot hold (a page too large for it, say), or a second, different
    /// shape.
    fn bind(&self, shape: &StateShape) -> Result<(), String>;

    /// What the store is used for.
    fn uses(&self) -> StateUses;

    /// The engine leaves no state at a fork, for the reason `why`: the store names none from
    /// here on, and [Self::uses] says so.
    ///
    /// # Errors
    /// The operator asked for the use by name: it is refused, not dropped.
    fn refuse_forks(&self, why: &str) -> Result<(), String> {
        if self.uses().fork {
            Err(why.to_owned())
        } else {
            Ok(())
        }
    }

    /// The bytes of pages and tails the store takes now without dropping them.
    fn room(&self) -> usize;

    /// Queues whole pages of the sequence whose ids are `tokens` ([state_ids]), from page
    /// `first_page` on: `pages` is one page after another. Returns at once; false says the
    /// store dropped them.
    fn put_pages(
        &self,
        tokens: &Arc<[u32]>,
        first_page: usize,
        pages: Vec<u8>,
        tier: StateTier,
    ) -> bool;

    /// Queues the tail of the state at position `tokens.len()`: the rows past the last whole
    /// page, then the recurrent state. It is written after every page queued before it, and it
    /// is what makes the position resumable. Returns at once; false says the store dropped it.
    fn put_tail(
        &self,
        tokens: &Arc<[u32]>,
        partial: Vec<u8>,
        point: Vec<u8>,
        tier: StateTier,
    ) -> bool;

    /// The positions a second the engine forwarded a long prompt at, each time it measures
    /// one: what a store weighs the wait for a state against.
    fn note_forward_rate(&self, _positions_per_second: f64) {}

    /// Whether, since the last call, the store found a page missing that it had been handed
    /// before: the pool gave it up, or dropped it on the way. The engine then records the
    /// sequences it holds from their first page again, rather than trust what it sent.
    fn lost(&self) -> bool {
        false
    }

    /// The state of the longest beginning of `prompt` (its ids as [state_ids] names them) the
    /// store holds whole, when one ends past position `above` and before the prompt's last id,
    /// and the position the prompt forks from the store's sequences at, when that is further
    /// still ([Resumed]). This is the one method that may wait on a network; the request's own
    /// thread calls it.
    fn resume(&self, prompt: &[u32], above: usize) -> Resumed;

    /// The ids of the longest state the store holds past position `above` that agree with
    /// `prompt` id for id up to their last, when that last id is another than the prompt's
    /// there.
    ///
    /// A chat template may end a prompt on an id that its next turn merges into another, so a
    /// conversation's next prompt parts from its recorded state at that one id. A caller that
    /// can spell the prompt with these ids instead (the same bytes) hands that spelling to
    /// [Self::resume]. `None` - the default - when the longest state is the prompt's own
    /// spelling or there is none. It may wait on a network, as [Self::resume] may.
    fn spelling(&self, _prompt: &[u32], _above: usize) -> Option<Vec<u32>> {
        None
    }

    /// One line for the boot log: where the store is and what it is used for.
    fn describe(&self) -> String;
}

static INSTALLED: OnceLock<Arc<dyn StateStore>> = OnceLock::new();

/// Makes `store` the process's state store. A serving engine started afterwards records to it
/// and resumes from it.
///
/// # Errors
/// A store is already installed: a process serves one model against one store.
pub fn install(store: Arc<dyn StateStore>) -> Result<(), String> {
    INSTALLED
        .set(store)
        .map_err(|_| "a state store is already installed in this process".to_owned())
}

/// The process's state store, when one was installed.
#[must_use]
pub fn installed() -> Option<Arc<dyn StateStore>> {
    INSTALLED.get().cloned()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vision::ImageGrid;

    /// An image of `rows` by `columns` at `start` whose key counts up from `key`.
    fn image(start: usize, rows: usize, columns: usize, key: u8) -> ImageSpan {
        ImageSpan {
            start,
            grid: ImageGrid {
                n_llm_h: rows,
                n_llm_w: columns,
                best_height: rows * 28,
                best_width: columns * 28,
                line_stride: columns + 1,
            },
            key: std::array::from_fn(|byte| key + byte as u8),
        }
    }

    #[test]
    fn text_is_named_by_its_ids_and_an_image_by_its_content() {
        let ids: Vec<u32> = (0..40).collect();
        assert!(matches!(state_ids(&ids, []), Cow::Borrowed(same) if same == ids));
        // An image past the ids names none of them.
        assert!(matches!(
            state_ids(&ids, [image(40, 2, 3, 7)]),
            Cow::Borrowed(_)
        ));

        // Two rows of three and their newlines between two delimiters: ten positions.
        let span = image(5, 2, 3, 7);
        assert_eq!(span.end(), 15);
        let named = state_ids(&ids, [span]);
        assert_eq!((&named[..5], &named[15..]), (&ids[..5], &ids[15..]));
        assert!(named[5..15].iter().all(|name| name & IMAGE_NAME != 0));
        // The same picture has the same names wherever it stands, and another has its own.
        let moved = state_ids(&ids, [image(20, 2, 3, 7)]);
        assert_eq!(named[5..15], moved[20..30]);
        let other = state_ids(&ids, [image(5, 2, 3, 8)]);
        assert!(named[5..15].iter().zip(&other[5..15]).all(|(a, b)| a != b));
        // Eight positions say the whole key.
        let words: Vec<u32> = span
            .key
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| IMAGE_NAME | u32::from_le_bytes(*word))
            .collect();
        assert_eq!(named[5..13], words[..]);
    }

    #[test]
    fn a_state_that_ends_in_an_image_is_named_by_the_part_it_holds() {
        let ids = vec![9; 12];
        let (first, second) = (image(2, 1, 2, 3), image(7, 2, 3, 4));
        let named = state_ids(&ids, [first, second]);
        assert_eq!(first.end(), 7);
        assert_eq!(named[..2], [9, 9]);
        assert!(named[2..].iter().all(|name| name & IMAGE_NAME != 0));
        // The names of a prefix are the prefix of the names, wherever it ends.
        for at in 0..=ids.len() {
            assert_eq!(state_ids(&ids[..at], [first, second])[..], named[..at]);
        }
    }

    #[test]
    fn a_page_is_sixty_four_positions_of_rows() {
        let shape = StateShape {
            row_bytes: 1000,
            signature: "toy".to_owned(),
            rows_alone: false,
        };
        assert_eq!(shape.page_bytes(), 64_000);
    }

    #[test]
    fn the_uses_are_named_one_by_one() {
        assert_eq!(StateUses::parse(Some("  ")), Ok(StateUses::ALL));
        let spill = StateUses::parse(Some("spill")).unwrap();
        assert!(spill.spill && !spill.resume && !spill.record && !spill.fork);
        let fork = StateUses::parse(Some("record,fork")).unwrap();
        assert!(fork.fork && fork.record && !fork.resume);
        assert!(StateUses::parse(Some("resume;record")).is_err());
    }
}
