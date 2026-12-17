//! Tool-call schema, parser and chat prompt rendering for coding agents.
//!
//! Tool calls use the portable tagged form:
//! `<tool_call>{"name":"read","arguments":{"path":"src/main.rs"}}</tool_call>`
//! The parser also accepts the bare JSON object, but never guesses a missing
//! name or non-object argument map.

use crate::json::Json;

#[derive(Debug, Clone, PartialEq)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    /// JSON Schema object, usually with `type`, `properties`, `required`.
    pub parameters: Json,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ToolCall {
    pub name: String,
    pub arguments: Json,
}

fn escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

pub fn render_json(j: &Json) -> String {
    match j {
        Json::Null => "null".into(),
        Json::Bool(b) => b.to_string(),
        Json::Num(n) => n.to_string(),
        Json::Str(s) => escape(s),
        Json::Arr(a) => format!(
            "[{}]",
            a.iter().map(render_json).collect::<Vec<_>>().join(",")
        ),
        Json::Obj(pairs) => format!(
            "{{{}}}",
            pairs
                .iter()
                .map(|(k, v)| format!("{}:{}", escape(k), render_json(v)))
                .collect::<Vec<_>>()
                .join(",")
        ),
    }
}

/// Parse a JSON array of tool definitions.
pub fn parse_tools(text: &str) -> Result<Vec<ToolSpec>, String> {
    let root = Json::parse(text).map_err(|e| format!("tools json: {e}"))?;
    let arr = root
        .as_arr()
        .ok_or_else(|| "tools json must be an array".to_string())?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        if item.as_obj().is_none() {
            return Err(format!("tool {i}: expected an object"));
        }
        let name = item
            .get("name")
            .and_then(Json::as_str)
            .ok_or_else(|| format!("tool {i}: missing name"))?
            .trim()
            .to_string();
        if name.is_empty() {
            return Err(format!("tool {i}: empty name"));
        }
        let description = item
            .get("description")
            .and_then(Json::as_str)
            .unwrap_or("")
            .to_string();
        let parameters = item
            .get("parameters")
            .cloned()
            .ok_or_else(|| format!("tool {i}: missing parameters"))?;
        if parameters.as_obj().is_none() {
            return Err(format!("tool {i}: parameters must be an object"));
        }
        if out.iter().any(|t: &ToolSpec| t.name == name) {
            return Err(format!("duplicate tool name {name}"));
        }
        out.push(ToolSpec {
            name,
            description,
            parameters,
        });
    }
    Ok(out)
}

/// Format a system prompt listing tools plus the user turn.
pub fn format_tool_prompt(tools: &[ToolSpec], user: &str) -> String {
    let mut s = String::from(
        "You can call tools. Reply with a tool call only when needed.\n\
         Use exactly this shape: <tool_call>{\"name\":\"...\",\"arguments\":{...}}</tool_call>\n",
    );
    for t in tools {
        s.push_str(&format!(
            "- {}: {} parameters={}\n",
            t.name,
            t.description,
            render_json(&t.parameters)
        ));
    }
    s.push_str("\nUser: ");
    s.push_str(user);
    s
}

/// Parse one tool call, tagged or bare JSON.
pub fn parse_tool_call(text: &str) -> Result<ToolCall, String> {
    let mut body = text.trim();
    if let Some(start) = body.find("<tool_call>") {
        let after = &body[start + "<tool_call>".len()..];
        let end = after
            .find("</tool_call>")
            .ok_or_else(|| "tool_call tag is not closed".to_string())?;
        body = &after[..end];
    }
    let v = Json::parse(body.trim()).map_err(|e| format!("tool_call json: {e}"))?;
    if v.as_obj().is_none() {
        return Err("tool_call must be an object".into());
    }
    let name = v
        .get("name")
        .and_then(Json::as_str)
        .ok_or_else(|| "tool_call missing string name".to_string())?
        .trim()
        .to_string();
    if name.is_empty() {
        return Err("tool_call has an empty name".into());
    }
    let arguments = v
        .get("arguments")
        .cloned()
        .ok_or_else(|| "tool_call missing arguments".to_string())?;
    if arguments.as_obj().is_none() {
        return Err("tool_call arguments must be an object".into());
    }
    Ok(ToolCall { name, arguments })
}

/// Check that a call names a known tool and supplies every required argument.
pub fn validate_call(call: &ToolCall, tools: &[ToolSpec]) -> Result<(), String> {
    let spec = tools
        .iter()
        .find(|t| t.name == call.name)
        .ok_or_else(|| format!("unknown tool {}", call.name))?;
    let args = call
        .arguments
        .as_obj()
        .ok_or_else(|| "arguments must be an object".to_string())?;
    let required = spec
        .parameters
        .get("required")
        .and_then(Json::as_arr)
        .unwrap_or(&[]);
    for r in required {
        let key = r
            .as_str()
            .ok_or_else(|| "required entry must be a string".to_string())?;
        if !args.iter().any(|(k, _)| k == key) {
            return Err(format!(
                "tool {} missing required argument {key}",
                call.name
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOOLS: &str = r#"[
        {"name":"read_file","description":"read a file",
         "parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}},
        {"name":"run","description":"run a command",
         "parameters":{"type":"object","properties":{"cmd":{"type":"string"}}}}
    ]"#;

    #[test]
    fn parses_tool_definitions_and_renders_prompt() {
        let tools = parse_tools(TOOLS).unwrap();
        assert_eq!(tools.len(), 2);
        let prompt = format_tool_prompt(&tools, "fix the build");
        assert!(prompt.contains("read_file"));
        assert!(prompt.contains("<tool_call>"));
        assert!(prompt.contains("fix the build"));
        assert!(parse_tools("{}").is_err());
        assert!(parse_tools(r#"[{"name":"x","parameters":"bad"}]"#).is_err());
    }

    #[test]
    fn parses_tagged_and_bare_calls() {
        let c = parse_tool_call(
            r#"<tool_call>{"name":"read_file","arguments":{"path":"a.rs"}}</tool_call>"#,
        )
        .unwrap();
        assert_eq!(c.name, "read_file");
        assert_eq!(c.arguments.get("path").and_then(Json::as_str), Some("a.rs"));
        let bare = parse_tool_call(r#"{"name":"run","arguments":{"cmd":"ls"}}"#).unwrap();
        assert_eq!(bare.name, "run");
        assert!(parse_tool_call(r#"{"name":"x"}"#).is_err());
        assert!(parse_tool_call("<tool_call>{}</tool_call>").is_err());
        assert!(parse_tool_call(r#"{"name":"x","arguments":[]}"#).is_err());
    }

    #[test]
    fn validates_name_and_required_arguments() {
        let tools = parse_tools(TOOLS).unwrap();
        let good = parse_tool_call(r#"{"name":"read_file","arguments":{"path":"x"}}"#).unwrap();
        validate_call(&good, &tools).unwrap();
        let missing = parse_tool_call(r#"{"name":"read_file","arguments":{}}"#).unwrap();
        assert!(validate_call(&missing, &tools).is_err());
        let unknown = parse_tool_call(r#"{"name":"write","arguments":{}}"#).unwrap();
        assert!(validate_call(&unknown, &tools).is_err());
        assert_eq!(render_json(&Json::Str("a\nb\"".into())), "\"a\\nb\\\"\"");
    }
}
