//! Render the chat template stored in GGUF rather than inserting Jinja source into prompts.
use crate::{message_content_to_string, ChatMessage};
use minijinja::{context, Environment, Error, ErrorKind};
use serde_json::json;
use std::borrow::Cow;

pub(crate) fn render(
    source: &str,
    messages: &[ChatMessage],
    reasoning_effort: &str,
) -> Result<String, String> {
    let source = normalize_generation_blocks(source);
    let mut env = Environment::new();
    env.set_trim_blocks(true);
    env.set_lstrip_blocks(true);
    env.set_fuel(Some(1_000_000));
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    env.add_function(
        "raise_exception",
        |message: String| -> Result<String, Error> {
            Err(Error::new(ErrorKind::InvalidOperation, message))
        },
    );
    env.add_function("strftime_now", |format: String| {
        chrono::Utc::now().format(&format).to_string()
    });
    let messages: Vec<_> = messages
        .iter()
        .map(|m| json!({"role":m.role,"content":message_content_to_string(&m.content)}))
        .collect();
    let bos = if source.contains("[INST]") {
        "<s>"
    } else {
        "<|begin_of_text|>"
    };
    env.add_template("chat", source.as_ref())
        .map_err(|e| format!("invalid GGUF chat template: {e}"))?;
    env.get_template("chat").map_err(|e|e.to_string())?.render(context!(
        messages=>messages,add_generation_prompt=>true,
        enable_thinking=>false,reasoning_effort=>reasoning_effort,bos_token=>bos,eos_token=>"<|end_of_text|>",
    )).map_err(|e|format!("GGUF chat template render failed: {e}"))
}

// Hugging Face uses these blocks to track assistant-token masks. A true
// conditional renders the same body in MiniJinja and preserves trim controls.
fn normalize_generation_blocks(source: &str) -> Cow<'_, str> {
    let mut rewritten = Cow::Borrowed(source);
    if !source.contains("endgeneration") {
        return rewritten;
    }

    // Let MiniJinja identify actual statements so quoted text, raw blocks and
    // comments that happen to contain marker spellings remain unchanged.
    let parser = Environment::new();
    while let Err(error) = parser.template_from_str(&rewritten) {
        let Some(range) = error.range() else { break };
        let replacement = match (error.detail(), rewritten.get(range.clone())) {
            (Some("unknown statement generation"), Some("generation")) => "if true",
            (Some("unknown statement endgeneration"), Some("endgeneration")) => "endif",
            _ => break,
        };
        rewritten.to_mut().replace_range(range, replacement);
    }
    rewritten
}

#[cfg(test)]
mod tests {
    #[test]
    fn generation_blocks_render_the_body_and_keep_trim_controls() {
        let source = "A \n{%- generation -%}\n B \n{%- endgeneration -%}\n C";
        assert_eq!(super::render(source, &[], "low").unwrap(), "ABC");
    }

    #[test]
    fn generation_markers_inside_raw_or_string_literals_stay_literal() {
        let source = r#"{% raw %}{% generation %}{% endraw %}{{ "{%- endgeneration -%}" }}"#;
        assert_eq!(super::normalize_generation_blocks(source), source);
        assert_eq!(
            super::render(source, &[], "low").unwrap(),
            "{% generation %}{%- endgeneration -%}"
        );
    }

    #[test]
    fn absent_tools_do_not_enable_tool_instructions() {
        assert_eq!(
            super::render(
                "{% if tools is defined %}tool mode{% else %}chat mode{% endif %}",
                &[],
                "low",
            )
            .unwrap(),
            "chat mode"
        );
    }
    #[test]
    fn renders_roles_without_treating_user_content_as_template_code() {
        let messages = [crate::ChatMessage {
            role: "user".into(),
            content: serde_json::json!("{{ 7 * 7 }}"),
        }];
        let template="{% for message in messages %}<|start|>{{ message.role }}<|message|>{{ message.content }}<|end|>{% endfor %}{% if add_generation_prompt %}<|start|>assistant{% endif %}";
        assert_eq!(
            super::render(template, &messages, "low").unwrap(),
            "<|start|>user<|message|>{{ 7 * 7 }}<|end|><|start|>assistant"
        );
    }
}
