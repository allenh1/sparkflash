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

//! A checkpoint's chat template, compiled the way its producer's tooling compiles it (milestone 6,
//! line P; the checkpoint's own template builds the prompt, D173; minijinja renders it, D178).
//!
//! The environment follows Hugging Face Transformers' chat-template environment
//! (`_compile_jinja_template` in transformers/utils/chat_template_utils.py, Apache-2.0; see
//! NOTICE): Jinja with `trim_blocks` and `lstrip_blocks`, loop controls, the `{% generation %}`
//! tag, `raise_exception`, `strftime_now`, and a `tojson` filter that is Python's `json.dumps`.
//! No Transformers source is copied; this is an independent implementation on MiniJinja. Values
//! print as Python prints them (`None`, `True`, `['a']`), because the template's own output is
//! what the producer tokenized.

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::ops::Range;
use std::time::{SystemTime, UNIX_EPOCH};

use minijinja::value::{Kwargs, Rest, Serde, Value as JinjaValue, ValueKind};
use minijinja::{AutoEscape, Environment, Error, ErrorKind, UndefinedBehavior};
use serde_json::Value;
use sparkflash_model::PromptError;

/// The template's name inside its environment.
const NAME: &str = "chat_template";

/// The names the environment provides, which are not the template's inputs.
const GLOBALS: [&str; 9] = [
    "raise_exception",
    "strftime_now",
    "namespace",
    "range",
    "dict",
    "cycler",
    "joiner",
    "debug",
    "lipsum",
];

/// The time `strftime_now` reads: the wall clock, or a fixed instant for tests and corpora.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Clock {
    System,
    /// Seconds since the Unix epoch, UTC.
    Fixed(i64),
}

impl Clock {
    fn now(self) -> i64 {
        match self {
            Self::Fixed(seconds) => seconds,
            Self::System => match SystemTime::now().duration_since(UNIX_EPOCH) {
                Ok(elapsed) => elapsed.as_secs() as i64,
                Err(before) => -(before.duration().as_secs() as i64),
            },
        }
    }
}

/// The error a template raises through `raise_exception`, kept apart from engine errors so the
/// server answers it as the client's mistake with the template's own words.
#[derive(Debug)]
struct Raised(String);

impl std::fmt::Display for Raised {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Raised {}

/// One compiled chat template.
pub struct ChatTemplate {
    env: Environment<'static>,
    variables: BTreeSet<String>,
}

impl std::fmt::Debug for ChatTemplate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChatTemplate")
            .field("variables", &self.variables)
            .finish()
    }
}

impl ChatTemplate {
    /// Compiles `source`. A template that does not compile is refused, naming its line.
    pub fn compile(source: &str, clock: Clock) -> Result<Self, String> {
        let source = rewrite_generation_tags(source)?;
        let self_reads = self_assigned_reads(&source)?;
        let mut env = Environment::new();
        let syntax = minijinja::syntax::SyntaxConfig::builder()
            .trim_blocks(true)
            .lstrip_blocks(true)
            .keep_trailing_newline(false)
            .build()
            .map_err(|error| format!("the chat template's syntax settings: {error}"))?;
        env.set_syntax(syntax);
        env.set_undefined_behavior(UndefinedBehavior::Lenient);
        env.set_auto_escape_callback(|_| AutoEscape::None);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.set_formatter(python_formatter);
        env.add_function(
            "raise_exception",
            |message: String| -> Result<JinjaValue, Error> {
                Err(Error::new(ErrorKind::InvalidOperation, message.clone())
                    .with_source(Raised(message)))
            },
        );
        env.add_function(
            "strftime_now",
            move |format: String| -> Result<String, Error> {
                strftime(&format, clock.now())
                    .map_err(|message| Error::new(ErrorKind::InvalidOperation, message))
            },
        );
        env.add_filter("tojson", tojson);
        // jinja2's answers where minijinja's differ: none is not iterable; strings and mappings
        // are sequences (they have a length and an index).
        env.add_test("iterable", |value: &JinjaValue| python_iterable(value));
        env.add_test("sequence", |value: &JinjaValue| {
            matches!(
                value.kind(),
                ValueKind::Undefined | ValueKind::String | ValueKind::Seq | ValueKind::Map
            )
        });
        env.add_template_owned(NAME, source)
            .map_err(|error| format!("the chat template does not compile: {}", describe(&error)))?;
        let template = env.get_template(NAME).map_err(|error| describe(&error))?;
        let variables = template
            .undeclared_variables(false)
            .into_iter()
            .chain(self_reads)
            .filter(|name| !GLOBALS.contains(&name.as_str()))
            .collect();
        Ok(Self { env, variables })
    }

    /// The names the template reads from its inputs: `messages`, `tools`, the special-token
    /// strings, and any keyword switch such as `enable_thinking`.
    pub fn variables(&self) -> &BTreeSet<String> {
        &self.variables
    }

    /// Renders the template over `context`. `raise_exception` is the client's error with the
    /// template's message; any other failure is the server's, naming the template's line.
    pub fn render(&self, context: &serde_json::Map<String, Value>) -> Result<String, PromptError> {
        let template = self.env.get_template(NAME).map_err(|error| {
            PromptError::internal(format!("the chat template: {}", describe(&error)))
        })?;
        template
            .render(JinjaValue::from(Serde(context)))
            .map_err(|error| {
                if let Some(raised) = raised(&error) {
                    PromptError::invalid(raised, Some("messages"), Some("invalid_request_error"))
                } else {
                    PromptError::internal(format!("the chat template failed: {}", describe(&error)))
                }
            })
    }
}

fn raised(error: &Error) -> Option<String> {
    let mut source: Option<&(dyn std::error::Error + 'static)> = Some(error);
    while let Some(current) = source {
        if let Some(raised) = current.downcast_ref::<Raised>() {
            return Some(raised.0.clone());
        }
        source = current.source();
    }
    None
}

fn describe(error: &Error) -> String {
    let detail = error
        .detail()
        .map(str::to_string)
        .unwrap_or_else(|| error.kind().to_string());
    match error.line() {
        Some(line) => format!("line {line}: {detail}"),
        None => detail,
    }
}

/// Rewrites `{% generation %}` to `{% if true %}` and `{% endgeneration %}` to `{% endif %}`,
/// keeping each tag's whitespace markers, so templates that mark the assistant's span for
/// training compile and render the same text. Comments, raw blocks and expressions are skipped.
pub fn rewrite_generation_tags(source: &str) -> Result<String, String> {
    let mut out = String::with_capacity(source.len());
    let mut at = 0;
    for tag in statement_tags(source)? {
        out.push_str(&source[at..tag.start]);
        let (open, body, close) = tag_parts(&source[tag.clone()]);
        match body.trim() {
            "generation" => {
                let _ = write!(out, "{{%{open} if true {close}%}}");
            }
            "endgeneration" => {
                let _ = write!(out, "{{%{open} endif {close}%}}");
            }
            _ => out.push_str(&source[tag.clone()]),
        }
        at = tag.end;
    }
    out.push_str(&source[at..]);
    Ok(out)
}

/// The byte ranges of `source`'s statement tags (`{% ... %}`), in order. Comments, expressions,
/// raw blocks and the raw tags themselves are skipped.
fn statement_tags(source: &str) -> Result<Vec<Range<usize>>, String> {
    let mut tags = Vec::new();
    let mut at = 0;
    let mut raw = false;
    while let Some(found) = source[at..].find('{') {
        let start = at + found;
        let rest = &source[start..];
        if rest.starts_with("{#") && !raw {
            let end = rest
                .find("#}")
                .ok_or("the chat template has an unclosed {# comment")?;
            at = start + end + 2;
        } else if rest.starts_with("{{") && !raw {
            at = start + tag_end(rest, "}}").ok_or("the chat template has an unclosed {{")?;
        } else if rest.starts_with("{%") {
            let end = start + tag_end(rest, "%}").ok_or("the chat template has an unclosed {%")?;
            let word = tag_parts(&source[start..end]).1.trim();
            if raw {
                raw = word != "endraw";
            } else if word == "raw" {
                raw = true;
            } else {
                tags.push(start..end);
            }
            at = end;
        } else {
            at = start + 1;
        }
    }
    Ok(tags)
}

/// A statement tag's opening marker, body and closing marker (`{%- set x = 1 %}` gives `-`,
/// ` set x = 1 `, ``).
fn tag_parts(tag: &str) -> (&str, &str, &str) {
    let (open, body) = split_marker_front(&tag[2..tag.len() - 2]);
    let (body, close) = split_marker_back(body);
    (open, body, close)
}

/// The inputs a template reads through a `{% set name = expression %}` whose expression reads
/// `name` itself, as `{% set enable_thinking = enable_thinking | default(true) %}` does, when no
/// earlier `set` assigned `name`. MiniJinja's `undeclared_variables` marks the target assigned
/// before it walks the expression, so it misses these reads; each expression is handed to
/// MiniJinja's own parser here, and only the order of the `set` statements is read from the text.
fn self_assigned_reads(source: &str) -> Result<BTreeSet<String>, String> {
    let mut assigned = BTreeSet::new();
    let mut reads = BTreeSet::new();
    for tag in statement_tags(source)? {
        let body = tag_parts(&source[tag]).1.trim();
        let Some(rest) = body.strip_prefix("set") else {
            continue;
        };
        if !rest.starts_with(char::is_whitespace) {
            continue;
        }
        let rest = rest.trim_start();
        let name_end = rest
            .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .unwrap_or(rest.len());
        let (name, after) = rest.split_at(name_end);
        let Some(expression) = after.trim_start().strip_prefix('=') else {
            continue;
        };
        if name.is_empty() || expression.starts_with('=') {
            continue;
        }
        if !assigned.contains(name) {
            let env = Environment::new();
            let text = format!("{{{{ {expression} }}}}");
            let probe = env
                .template_from_str(&text)
                .map_err(|error| format!("`set {name}`: {}", describe(&error)))?;
            if probe.undeclared_variables(false).contains(name) {
                reads.insert(name.to_string());
            }
        }
        assigned.insert(name.to_string());
    }
    Ok(reads)
}

/// The index just past the `close` that ends the tag opening `text`, skipping quoted strings.
fn tag_end(text: &str, close: &str) -> Option<usize> {
    let bytes = text.as_bytes();
    let mut index = 2;
    let mut quote: Option<u8> = None;
    while index < bytes.len() {
        let byte = bytes[index];
        match quote {
            Some(q) if byte == b'\\' => {
                let _ = q;
                index += 2;
                continue;
            }
            Some(q) if byte == q => quote = None,
            Some(_) => {}
            None if byte == b'"' || byte == b'\'' => quote = Some(byte),
            None if text[index..].starts_with(close) => return Some(index + close.len()),
            None => {}
        }
        index += 1;
    }
    None
}

fn split_marker_front(inner: &str) -> (&str, &str) {
    match inner.as_bytes().first() {
        Some(b'-' | b'+') => (&inner[..1], &inner[1..]),
        _ => ("", inner),
    }
}

fn split_marker_back(inner: &str) -> (&str, &str) {
    match inner.as_bytes().last() {
        Some(b'-' | b'+') => (&inner[..inner.len() - 1], &inner[inner.len() - 1..]),
        _ => (inner, ""),
    }
}

// ---------------------------------------------------------------------------------------------
// Printing values as Python prints them.

fn python_formatter(
    out: &mut minijinja::Output,
    _state: &mut minijinja::State,
    value: &JinjaValue,
) -> Result<(), Error> {
    let text = match value.kind() {
        ValueKind::Undefined => return Ok(()),
        ValueKind::String => {
            return out
                .write_str(value.as_str().unwrap_or_default())
                .map_err(|_| Error::new(ErrorKind::WriteFailure, "formatting failed"));
        }
        _ => python_str(value),
    };
    out.write_str(&text)
        .map_err(|_| Error::new(ErrorKind::WriteFailure, "formatting failed"))
}

/// jinja2's `iterable` test: anything Python can iterate, the undefined value included.
fn python_iterable(value: &JinjaValue) -> bool {
    matches!(
        value.kind(),
        ValueKind::Undefined
            | ValueKind::String
            | ValueKind::Seq
            | ValueKind::Map
            | ValueKind::Iterable
            | ValueKind::Plain
    ) && (value.kind() != ValueKind::Plain || value.try_iter().is_ok())
}

/// Python's `str()` of a value: strings raw, everything else as `repr()`.
fn python_str(value: &JinjaValue) -> String {
    match value.kind() {
        ValueKind::String => value.as_str().unwrap_or_default().to_string(),
        _ => python_repr(value),
    }
}

/// Python's `repr()` of a value, for the kinds a request's JSON can hold.
fn python_repr(value: &JinjaValue) -> String {
    match value.kind() {
        ValueKind::Undefined => String::new(),
        ValueKind::None => "None".to_string(),
        ValueKind::Bool => if value.is_true() { "True" } else { "False" }.to_string(),
        ValueKind::Number => python_number(value),
        ValueKind::String => python_repr_str(value.as_str().unwrap_or_default()),
        ValueKind::Seq => {
            let items: Vec<String> = value
                .try_iter()
                .map(|items| items.map(|item| python_repr(&item)).collect())
                .unwrap_or_default();
            format!("[{}]", items.join(", "))
        }
        ValueKind::Map => {
            let mut parts = Vec::new();
            if let Ok(keys) = value.try_iter() {
                for key in keys {
                    let item = value.get_item(&key).unwrap_or_default();
                    parts.push(format!("{}: {}", python_repr(&key), python_repr(&item)));
                }
            }
            format!("{{{}}}", parts.join(", "))
        }
        _ => value.to_string(),
    }
}

fn python_number(value: &JinjaValue) -> String {
    if value.is_integer() {
        return value.to_string();
    }
    match f64::try_from(value.clone()) {
        Ok(number) => python_float(number),
        Err(_) => value.to_string(),
    }
}

/// Python's `repr()` of a string: single quotes unless the text holds a single quote and no
/// double quote, with Python's escapes.
pub fn python_repr_str(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(text.len() + 2);
    out.push(quote);
    for ch in text.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || c as u32 == 0x7f => {
                let _ = write!(out, "\\x{:02x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// Python's `repr()` of a float: the shortest digits that read back, positional for exponents
/// from -4 to 15 (always with a fractional part), else `d.ddde±XX`.
pub fn python_float(number: f64) -> String {
    if number.is_nan() {
        return "nan".to_string();
    }
    if number.is_infinite() {
        return if number > 0.0 { "inf" } else { "-inf" }.to_string();
    }
    let scientific = format!("{number:e}");
    let (mantissa, exponent) = scientific
        .split_once('e')
        .expect("LowerExp writes an exponent");
    let exponent: i32 = exponent
        .parse()
        .expect("LowerExp writes an integer exponent");
    let (sign, mantissa) = match mantissa.strip_prefix('-') {
        Some(rest) => ("-", rest),
        None => ("", mantissa),
    };
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    if (-4..16).contains(&exponent) {
        if exponent >= 0 {
            let whole = exponent as usize + 1;
            if digits.len() <= whole {
                format!("{sign}{digits}{}.0", "0".repeat(whole - digits.len()))
            } else {
                format!("{sign}{}.{}", &digits[..whole], &digits[whole..])
            }
        } else {
            format!("{sign}0.{}{digits}", "0".repeat((-exponent - 1) as usize))
        }
    } else {
        let fraction = if digits.len() > 1 {
            format!(".{}", &digits[1..])
        } else {
            String::new()
        };
        let exp_sign = if exponent < 0 { '-' } else { '+' };
        format!(
            "{sign}{}{fraction}e{exp_sign}{:02}",
            &digits[..1],
            exponent.abs()
        )
    }
}

// ---------------------------------------------------------------------------------------------
// tojson: Python's json.dumps.

/// How `json.dumps` was called.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JsonStyle {
    pub ensure_ascii: bool,
    /// `None`: one line. `Some(text)`: a newline and `text` per level.
    pub indent: Option<String>,
    pub item_separator: String,
    pub key_separator: String,
    pub sort_keys: bool,
}

impl Default for JsonStyle {
    /// The template filter's defaults: `ensure_ascii=False`, one line, `", "` and `": "`.
    fn default() -> Self {
        Self {
            ensure_ascii: false,
            indent: None,
            item_separator: ", ".to_string(),
            key_separator: ": ".to_string(),
            sort_keys: false,
        }
    }
}

/// The filter takes `json.dumps`'s arguments in its order (`ensure_ascii`, `indent`, `separators`,
/// `sort_keys`), positionally or by name.
fn tojson(value: JinjaValue, args: Rest<JinjaValue>, kwargs: Kwargs) -> Result<JinjaValue, Error> {
    const NAMES: [&str; 4] = ["ensure_ascii", "indent", "separators", "sort_keys"];
    if args.len() > NAMES.len() {
        return Err(Error::new(
            ErrorKind::TooManyArguments,
            "tojson takes at most four arguments",
        ));
    }
    let mut given: [Option<JinjaValue>; 4] = Default::default();
    for (slot, arg) in given.iter_mut().zip(args.iter()) {
        *slot = Some(arg.clone());
    }
    for (index, name) in NAMES.iter().enumerate() {
        if let Some(value) = kwargs.get::<Option<JinjaValue>>(name)? {
            if given[index].is_some() {
                return Err(Error::new(
                    ErrorKind::InvalidOperation,
                    format!("tojson got {name} twice"),
                ));
            }
            given[index] = Some(value);
        }
    }
    kwargs.assert_all_used()?;
    let [ensure_ascii, indent, separators, sort_keys] = given;
    let mut style = JsonStyle::default();
    if let Some(ensure_ascii) = ensure_ascii {
        style.ensure_ascii = ensure_ascii.is_true();
    }
    if let Some(indent) = indent {
        if indent.is_integer() {
            let width = i64::try_from(indent.clone())?;
            style.indent = Some(" ".repeat(width.max(0) as usize));
        } else if let Some(text) = indent.as_str() {
            style.indent = Some(text.to_string());
        } else if !indent.is_none() {
            return Err(Error::new(
                ErrorKind::InvalidOperation,
                "tojson's indent is a number or a string",
            ));
        }
        if style.indent.is_some() {
            style.item_separator = ",".to_string();
        }
    }
    if let Some(separators) = separators {
        if !separators.is_none() {
            let pair: Vec<JinjaValue> = separators.try_iter()?.collect();
            match pair.as_slice() {
                [item, key] if item.as_str().is_some() && key.as_str().is_some() => {
                    style.item_separator = item.as_str().unwrap_or_default().to_string();
                    style.key_separator = key.as_str().unwrap_or_default().to_string();
                }
                _ => {
                    return Err(Error::new(
                        ErrorKind::InvalidOperation,
                        "tojson's separators are a pair of strings",
                    ));
                }
            }
        }
    }
    if let Some(sort_keys) = sort_keys {
        style.sort_keys = sort_keys.is_true();
    }
    let mut out = String::new();
    write_json(&mut out, &value, &style, 0)?;
    Ok(JinjaValue::from_safe_string(out))
}

/// Python's `json.dumps` of a request value with the given style. Integers print as integers and
/// floats as Python's `repr`.
pub fn python_json(value: &Value, style: &JsonStyle) -> String {
    let mut out = String::new();
    write_json(&mut out, &JinjaValue::from(Serde(value)), style, 0)
        .expect("a JSON value always serializes");
    out
}

fn write_json(
    out: &mut String,
    value: &JinjaValue,
    style: &JsonStyle,
    depth: usize,
) -> Result<(), Error> {
    match value.kind() {
        ValueKind::None => out.push_str("null"),
        ValueKind::Bool => out.push_str(if value.is_true() { "true" } else { "false" }),
        ValueKind::Number => {
            if value.is_integer() {
                out.push_str(&value.to_string());
            } else {
                let number = f64::try_from(value.clone())?;
                if number.is_nan() {
                    out.push_str("NaN");
                } else if number.is_infinite() {
                    out.push_str(if number > 0.0 {
                        "Infinity"
                    } else {
                        "-Infinity"
                    });
                } else {
                    out.push_str(&python_float(number));
                }
            }
        }
        ValueKind::String => {
            write_json_string(out, value.as_str().unwrap_or_default(), style.ensure_ascii)
        }
        ValueKind::Seq | ValueKind::Iterable => {
            let items: Vec<JinjaValue> = value.try_iter()?.collect();
            if items.is_empty() {
                out.push_str("[]");
                return Ok(());
            }
            out.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push_str(&style.item_separator);
                }
                newline(out, style, depth + 1);
                write_json(out, item, style, depth + 1)?;
            }
            newline(out, style, depth);
            out.push(']');
        }
        ValueKind::Map => {
            let mut entries = Vec::new();
            for key in value.try_iter()? {
                let item = value.get_item(&key)?;
                entries.push((json_key(&key)?, item));
            }
            if entries.is_empty() {
                out.push_str("{}");
                return Ok(());
            }
            if style.sort_keys {
                entries.sort_by(|a, b| a.0.cmp(&b.0));
            }
            out.push('{');
            for (index, (key, item)) in entries.iter().enumerate() {
                if index > 0 {
                    out.push_str(&style.item_separator);
                }
                newline(out, style, depth + 1);
                write_json_string(out, key, style.ensure_ascii);
                out.push_str(&style.key_separator);
                write_json(out, item, style, depth + 1)?;
            }
            newline(out, style, depth);
            out.push('}');
        }
        ValueKind::Undefined => {
            return Err(Error::new(
                ErrorKind::InvalidOperation,
                "Object of type Undefined is not JSON serializable",
            ));
        }
        other => {
            return Err(Error::new(
                ErrorKind::InvalidOperation,
                format!("a {other} value is not JSON serializable"),
            ));
        }
    }
    Ok(())
}

fn newline(out: &mut String, style: &JsonStyle, depth: usize) {
    if let Some(indent) = &style.indent {
        out.push('\n');
        for _ in 0..depth {
            out.push_str(indent);
        }
    }
}

/// A key as `json.dumps` writes it: strings as they are, and the scalars Python converts.
fn json_key(key: &JinjaValue) -> Result<String, Error> {
    match key.kind() {
        ValueKind::String => Ok(key.as_str().unwrap_or_default().to_string()),
        ValueKind::None => Ok("null".to_string()),
        ValueKind::Bool => Ok(if key.is_true() { "true" } else { "false" }.to_string()),
        ValueKind::Number => Ok(python_number(key)),
        other => Err(Error::new(
            ErrorKind::InvalidOperation,
            format!("keys must be str, int, float, bool or None, not {other}"),
        )),
    }
}

fn write_json_string(out: &mut String, text: &str, ensure_ascii: bool) {
    out.push('"');
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c if ensure_ascii && (c as u32) > 0x7e => {
                let mut units = [0u16; 2];
                for unit in c.encode_utf16(&mut units) {
                    let _ = write!(out, "\\u{unit:04x}");
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

// ---------------------------------------------------------------------------------------------
// strftime_now over a UTC instant, with the directives templates use.

const MONTHS: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];
const WEEKDAYS: [&str; 7] = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
];

/// The civil date of a day count from 1970-01-01 (proleptic Gregorian).
fn civil(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let year = yoe + era * 400 + i64::from(month <= 2);
    (year, month, day)
}

fn is_leap(year: i64) -> bool {
    (year % 4 == 0 && year % 100 != 0) || year % 400 == 0
}

/// Formats `seconds` since the epoch, UTC. A directive outside the supported set is refused by
/// name rather than printed wrong.
pub fn strftime(format: &str, seconds: i64) -> Result<String, String> {
    let days = seconds.div_euclid(86_400);
    let of_day = seconds.rem_euclid(86_400);
    let (year, month, day) = civil(days);
    let (hour, minute, second) = (of_day / 3600, of_day % 3600 / 60, of_day % 60);
    let weekday = (days + 3).rem_euclid(7) as usize; // 1970-01-01 was a Thursday.
    let cumulative = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334];
    let day_of_year = cumulative[month as usize - 1] + day + u32::from(month > 2 && is_leap(year));
    let hour12 = if hour % 12 == 0 { 12 } else { hour % 12 };
    let mut out = String::new();
    let mut chars = format.chars();
    while let Some(ch) = chars.next() {
        if ch != '%' {
            out.push(ch);
            continue;
        }
        let Some(directive) = chars.next() else {
            return Err("strftime_now: the format ends in a lone %".to_string());
        };
        let _ = match directive {
            'Y' => write!(out, "{year}"),
            'y' => write!(out, "{:02}", year.rem_euclid(100)),
            'm' => write!(out, "{month:02}"),
            'd' => write!(out, "{day:02}"),
            'e' => write!(out, "{day:>2}"),
            'b' => write!(out, "{}", &MONTHS[month as usize - 1][..3]),
            'B' => write!(out, "{}", MONTHS[month as usize - 1]),
            'a' => write!(out, "{}", &WEEKDAYS[weekday][..3]),
            'A' => write!(out, "{}", WEEKDAYS[weekday]),
            'H' => write!(out, "{hour:02}"),
            'I' => write!(out, "{hour12:02}"),
            'M' => write!(out, "{minute:02}"),
            'S' => write!(out, "{second:02}"),
            'p' => write!(out, "{}", if hour < 12 { "AM" } else { "PM" }),
            'j' => write!(out, "{day_of_year:03}"),
            '%' => write!(out, "%"),
            other => {
                return Err(format!(
                    "strftime_now: the directive %{other} is not supported"
                ));
            }
        };
    }
    Ok(out)
}

#[cfg(test)]
mod tests {

    #[test]
    fn type_tests_answer_as_jinja2_does() {
        // Columns: undefined, none, string, list, mapping, int, float, bool (checked against
        // jinja2 3.1.6 with the producer's environment).
        let values = ["u", "none", "'ab'", "[1]", "{'a': 1}", "3", "2.5", "true"];
        let expected = [
            ("iterable", "10111000"),
            ("sequence", "10111000"),
            ("mapping", "00001000"),
            ("number", "00000111"),
            ("integer", "00000100"),
            ("string", "00100000"),
            ("none", "01000000"),
            ("defined", "01111111"),
        ];
        for (test, row) in expected {
            let source: String = values
                .iter()
                .map(|v| format!("{{{{ 1 if ({v} is {test}) else 0 }}}}"))
                .collect();
            let template = ChatTemplate::compile(&source, Clock::Fixed(0)).unwrap();
            assert_eq!(
                template.render(&serde_json::Map::new()).unwrap(),
                row,
                "{test}"
            );
        }
    }
    use super::*;
    use serde_json::json;

    fn render(source: &str, context: Value) -> String {
        let template = ChatTemplate::compile(source, Clock::Fixed(0)).unwrap();
        let Value::Object(map) = context else {
            panic!("context is an object")
        };
        template.render(&map).unwrap()
    }

    // Expected texts below were produced by Python's jinja2 3.1.6 with the environment
    // transformers builds (trim_blocks=True, lstrip_blocks=True, loopcontrols), and by Python
    // 3's json.dumps for tojson.

    #[test]
    fn trim_and_lstrip_blocks_match_jinja2() {
        let source = "{% for m in messages %}\n    {% if m.role == 'user' %}\n<u>{{ m.content }}</u>\n    {% else %}\n<a>{{ m.content }}</a>\n    {% endif %}\n{% endfor %}\n{%- if add_generation_prompt %}<a>{% endif %}";
        let out = render(
            source,
            json!({"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}], "add_generation_prompt": true}),
        );
        assert_eq!(out, "<u>hi</u>\n<a>yo</a>\n<a>");
    }

    #[test]
    fn one_trailing_newline_is_dropped() {
        assert_eq!(render("x\n", json!({})), "x");
        assert_eq!(render("x\n\n", json!({})), "x\n");
    }

    #[test]
    fn tojson_default_separators_and_insertion_order() {
        let out = render(
            "{{ t | tojson }}",
            json!({"t": {"b": 1, "a": [1, "x", null, true]}}),
        );
        assert_eq!(out, r#"{"b": 1, "a": [1, "x", null, true]}"#);
    }

    #[test]
    fn tojson_indent_2_matches_python() {
        let out = render(
            "{{ t | tojson(indent=2) }}",
            json!({"t": {"b": [1, {}], "a": []}}),
        );
        assert_eq!(out, "{\n  \"b\": [\n    1,\n    {}\n  ],\n  \"a\": []\n}");
        // json.dumps's first positional argument is ensure_ascii, not indent.
        let out = render("{{ t | tojson(2) }}", json!({"t": [1]}));
        assert_eq!(out, "[1]");
        let out = render("{{ t | tojson(false, 1) }}", json!({"t": [1]}));
        assert_eq!(out, "[\n 1\n]");
    }

    #[test]
    fn tojson_sort_keys_and_separators() {
        let out = render(
            "{{ t | tojson(sort_keys=true) }}",
            json!({"t": {"b": 1, "a": 2}}),
        );
        assert_eq!(out, r#"{"a": 2, "b": 1}"#);
        let out = render(
            "{{ t | tojson(separators=(',', ':')) }}",
            json!({"t": {"b": [1, 2]}}),
        );
        assert_eq!(out, r#"{"b":[1,2]}"#);
    }

    #[test]
    fn tojson_writes_non_ascii_raw_unless_asked() {
        let out = render("{{ t | tojson }}", json!({"t": "é😀\u{1}\"\\\n"}));
        assert_eq!(out, "\"é😀\\u0001\\\"\\\\\\n\"");
        let out = render("{{ t | tojson(ensure_ascii=true) }}", json!({"t": "é😀"}));
        assert_eq!(out, r#""\u00e9\ud83d\ude00""#);
    }

    #[test]
    fn tojson_floats_print_as_python_repr() {
        let out = render(
            "{{ t | tojson }}",
            json!({"t": [1.0, 0.5, 1e-5, 1e20, 1e15, 123.456, -0.0, 0.0001, 1e16, 2]}),
        );
        assert_eq!(
            out,
            "[1.0, 0.5, 1e-05, 1e+20, 1000000000000000.0, 123.456, -0.0, 0.0001, 1e+16, 2]"
        );
    }

    #[test]
    fn none_true_false_and_lists_print_like_python() {
        let out = render(
            "{{ a }}|{{ b }}|{{ c }}|{{ d }}|{{ e }}|{{ f }}|{{ g }}",
            json!({"a": null, "b": true, "c": false, "d": ["x", 1, null], "e": {"k": "it's"}, "f": 2.0, "g": "raw"}),
        );
        assert_eq!(
            out,
            "None|True|False|['x', 1, None]|{'k': \"it's\"}|2.0|raw"
        );
    }

    #[test]
    fn pycompat_string_and_dict_methods() {
        let out = render(
            "{{ s.strip() }}|{{ s.split(',') | length }}|{{ s.strip().startswith('a') }}|{{ s.endswith(' ') }}|{{ s.replace('a', 'b') }}|{% for k, v in d.items() %}{{ k }}={{ v }};{% endfor %}|{{ d.get('x', 'none') }}",
            json!({"s": " a,b ", "d": {"p": 1, "q": 2}}),
        );
        assert_eq!(out, "a,b|2|True|True| b,b |p=1;q=2;|none");
    }

    #[test]
    fn break_and_continue_work() {
        let out = render(
            "{% for i in range(6) %}{% if i == 1 %}{% continue %}{% endif %}{% if i == 4 %}{% break %}{% endif %}{{ i }}{% endfor %}",
            json!({}),
        );
        assert_eq!(out, "023");
    }

    #[test]
    fn namespace_set_attribute() {
        let out = render(
            "{% set ns = namespace(n=0) %}{% for m in messages %}{% set ns.n = ns.n + 1 %}{% endfor %}{{ ns.n }}",
            json!({"messages": [1, 2, 3]}),
        );
        assert_eq!(out, "3");
    }

    #[test]
    fn raise_exception_is_an_invalid_request_with_the_template_message() {
        let template = ChatTemplate::compile(
            "{% if messages[0].role != 'user' %}{{ raise_exception('Conversations must start with a user message') }}{% endif %}",
            Clock::Fixed(0),
        )
        .unwrap();
        let context = json!({"messages": [{"role": "assistant"}]});
        let error = template.render(context.as_object().unwrap()).unwrap_err();
        assert_eq!(
            error.message(),
            "Conversations must start with a user message"
        );
        assert_eq!(error.code(), Some("invalid_request_error"));
        assert_eq!(error.param(), Some("messages"));
    }

    #[test]
    fn other_render_failures_are_internal_and_name_the_line() {
        let template = ChatTemplate::compile("a\n{{ x.y.z }}", Clock::Fixed(0)).unwrap();
        let error = template.render(&serde_json::Map::new()).unwrap_err();
        assert!(error.param().is_none(), "{error:?}");
        assert!(error.message().contains("line 2"), "{}", error.message());
    }

    #[test]
    fn generation_tags_are_accepted_and_keep_whitespace_control() {
        let out = render(
            "<a>\n{%- generation -%}\n  {{ x }}  \n{%- endgeneration -%}\n</a>{% generation %}y{% endgeneration %}",
            json!({"x": "body"}),
        );
        assert_eq!(out, "<a>body</a>y");
        let kept =
            rewrite_generation_tags("{# {% generation %} #}{{ '{% generation %}' }}").unwrap();
        assert_eq!(kept, "{# {% generation %} #}{{ '{% generation %}' }}");
        let raw = rewrite_generation_tags("{% raw %}{% generation %}{% endraw %}").unwrap();
        assert_eq!(raw, "{% raw %}{% generation %}{% endraw %}");
    }

    #[test]
    fn strftime_now_uses_the_injected_clock() {
        // 2026-12-04 13:05:09 UTC, a Friday, day 338.
        let template = ChatTemplate::compile(
            "{{ strftime_now('%Y-%m-%d %H:%M:%S %a %A %b %B %e %I%p %j %y %%') }}",
            Clock::Fixed(1_796_389_509),
        )
        .unwrap();
        let out = template.render(&serde_json::Map::new()).unwrap();
        assert_eq!(
            out,
            "2026-12-04 13:05:09 Fri Friday Dec December  4 01PM 338 26 %"
        );
        assert_eq!(strftime("%d %B %Y", 0).unwrap(), "01 January 1970");
        assert_eq!(
            strftime("%Y-%m-%d %j", 951_782_400).unwrap(),
            "2000-02-29 060"
        );
    }

    #[test]
    fn an_unknown_strftime_directive_is_refused_by_name() {
        let error = strftime("%Z", 0).unwrap_err();
        assert!(error.contains("%Z"), "{error}");
        let template = ChatTemplate::compile("{{ strftime_now('%Q') }}", Clock::Fixed(0)).unwrap();
        let error = template.render(&serde_json::Map::new()).unwrap_err();
        assert!(error.message().contains("%Q"), "{}", error.message());
    }

    #[test]
    fn undeclared_variables_lists_kwargs_and_excludes_globals() {
        let template = ChatTemplate::compile(
            "{% set ns = namespace(a=1) %}{% for m in messages %}{{ m.content }}{% endfor %}{% if enable_thinking is defined %}{{ bos_token }}{% endif %}{{ strftime_now('%Y') }}{{ raise_exception('x') if false }}",
            Clock::Fixed(0),
        )
        .unwrap();
        let names: Vec<&str> = template.variables().iter().map(String::as_str).collect();
        assert_eq!(names, vec!["bos_token", "enable_thinking", "messages"]);
    }

    #[test]
    fn a_set_that_reads_its_own_name_first_reads_an_input() {
        // Laguna-S-2.1's shipped template opens this way; a later self-referencing set of a name
        // already assigned reads the local, and a namespace attribute is no input.
        let template = ChatTemplate::compile(
            "{%- set enable_thinking = enable_thinking | default(true) -%}\n{%- set n = 1 %}{% set n = n + 1 %}{% set ns = namespace(k=0) %}{% set ns.k = ns.k + 1 %}{{ '{% set quoted = quoted %}' }}{% if enable_thinking %}{{ n }}{% endif %}",
            Clock::Fixed(0),
        )
        .unwrap();
        let names: Vec<&str> = template.variables().iter().map(String::as_str).collect();
        assert_eq!(names, vec!["enable_thinking"]);
    }

    #[test]
    fn a_template_that_does_not_compile_is_refused_naming_the_line() {
        let error = ChatTemplate::compile("ok\n{% if %}", Clock::Fixed(0)).unwrap_err();
        assert!(error.contains("does not compile"), "{error}");
        assert!(error.contains("line 2"), "{error}");
    }

    #[test]
    fn python_json_of_a_request_value() {
        let value = json!({"q": "x", "n": [1, 2.5, 3e-7]});
        assert_eq!(
            python_json(&value, &JsonStyle::default()),
            r#"{"q": "x", "n": [1, 2.5, 3e-07]}"#
        );
    }
}
