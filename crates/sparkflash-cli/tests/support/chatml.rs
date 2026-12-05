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

//! The chat template a test checkpoint ships. A served checkpoint's prompt comes from its own
//! template (D219), so a fixture without one is refused; this one writes ChatML turns, which
//! the fixtures' tokenizers spell as special tokens.

use std::path::Path;

/// ChatML, as `transformers` renders a template: each message as `<|im_start|>role`, its text and
/// `<|im_end|>`, then the assistant's opening when the generation prompt is asked for.
pub const TEMPLATE: &str = "{% for message in messages %}<|im_start|>{{ message.role }}\n\
{{ message.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";

/// Writes [TEMPLATE] as the checkpoint's `chat_template.jinja`.
pub fn write(directory: &Path) {
    std::fs::write(directory.join("chat_template.jinja"), TEMPLATE)
        .expect("the chat template writes");
}
