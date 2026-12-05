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

//! Reply parsers, named by the format a model writes its reply in.
//!
//! A model's raw output carries its reasoning, its answer and its tool calls in one text stream;
//! each format here splits that stream back into the engine's reasoning, content and tool-call
//! events. A format is a grammar, not a model: several models may write the same one.
//!
//! * [dsml]: DeepSeek's `<｜DSML｜ calls>` blocks, parsed at the router.
//! * [tool_call_arg_key]: `<tool_call>name<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>`.
//! * [tool_call_function]: `<tool_call><function=name><parameter=k>v</parameter></function></tool_call>`.
//! * [typed_messages]: typed model messages with a JSON invocation body.
//!
//! [tool_block] is the `<tool_call>` block framing the two `tool_call_*` formats share.

pub mod dsml;
pub mod tool_block;
pub mod tool_call_arg_key;
pub mod tool_call_function;
pub mod typed_messages;
