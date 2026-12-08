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

//! `sparkflash models`: what this binary can serve.
//!
//! The command reads the shipped layouts' releases rather than a second table, so the list is the
//! same fact the web control plane and the HTTP surface use. A release's vocabulary is its
//! checkpoint's, which this list does not read (D231: the served id is the checkpoint's hub id).

use std::process::ExitCode;

/// Render the model and engine catalogue.
#[must_use]
pub fn render() -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "{:<38} {:<24} {:>10} {:>10}  capabilities\n",
        "id", "weights", "context", "max out"
    ));
    for model in sparkflash_model::release_cards().iter() {
        let capabilities = format!(
            "{}{}{}{}",
            if model.capabilities.tools {
                "tools "
            } else {
                ""
            },
            if model.capabilities.thinking {
                "thinking "
            } else {
                ""
            },
            if model.capabilities.reasoning_effort {
                "reasoning "
            } else {
                ""
            },
            if model.capabilities.vision {
                "vision"
            } else {
                ""
            }
        );
        out.push_str(&format!(
            "{:<38} {:<24} {:>10} {:>10}  {}\n",
            model.id,
            model.weights_id,
            model.context_tokens,
            model.max_output_tokens,
            capabilities.trim_end()
        ));
    }
    out.push_str(&format!(
        "engines: {}\n",
        sparkflash_model::ENGINE_NAMES.join(", ")
    ));
    out
}

/// Entry point called by `main.rs`.
pub fn run() -> ExitCode {
    print!("{}", render());
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalogue_names_every_registered_model_and_engine() {
        let text = render();
        for model in sparkflash_model::release_cards().iter() {
            assert!(text.contains(&model.id), "missing {}", model.id);
            assert!(
                text.contains(&model.weights_id),
                "missing {}",
                model.weights_id
            );
        }
        for engine in sparkflash_model::ENGINE_NAMES {
            assert!(text.contains(engine), "missing engine {engine}");
        }
    }
}
