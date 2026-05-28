use axum::{
    body::Bytes,
    extract::{Multipart, State, DefaultBodyLimit},
    routing::post,
    Json, Router,
};
use tower_http::services::ServeDir;
use serde::{Deserialize, Serialize};
use base64::{Engine as _, engine::general_purpose};
use std::{env, net::SocketAddr, sync::Arc, process::Command};
use serde_json::json;

#[derive(Serialize)]
struct UIResponse {
    code: String,
    message: String,
}

#[derive(Deserialize)]
struct DeepSeekIncoming {
    prompt: String,
    current_code: String,
    use_thinking: bool,
}

#[derive(Serialize)]
struct DeepSeekPayload {
    model: String,
    messages: Vec<DeepSeekMessage>,
    temperature: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking: Option<serde_json::Value>,
}

#[derive(Serialize, Deserialize, Clone)]
struct DeepSeekMessage {
    role: String,
    content: String,
}

// --- Unified Gemini Structures ---
#[derive(Serialize, Deserialize, Debug, Clone)]
#[serde(rename_all = "camelCase")]
struct InlineData { mime_type: String, data: String }
#[derive(Serialize, Deserialize, Debug, Clone)]
#[serde(rename_all = "camelCase")]
struct FileData { mime_type: String, file_uri: String }
#[derive(Serialize, Deserialize, Debug, Clone)]
#[serde(rename_all = "camelCase")]
struct FunctionCall { name: String, args: serde_json::Value }
#[derive(Serialize, Deserialize, Debug, Clone)]
#[serde(rename_all = "camelCase")]
struct FunctionResponse { name: String, response: serde_json::Value }
#[derive(Serialize, Deserialize, Debug, Clone)]
#[serde(rename_all = "camelCase")]
struct Part {
    #[serde(skip_serializing_if = "Option::is_none")] text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")] inline_data: Option<InlineData>,
    #[serde(skip_serializing_if = "Option::is_none")] file_data: Option<FileData>,
    #[serde(skip_serializing_if = "Option::is_none")] function_call: Option<FunctionCall>,
    #[serde(skip_serializing_if = "Option::is_none")] function_response: Option<FunctionResponse>,
}
#[derive(Serialize, Deserialize, Debug, Clone)]
struct Content { role: String, parts: Vec<Part> }
#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
struct FunctionDeclaration { name: String, description: String, parameters: serde_json::Value }
#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
struct Tool { function_declarations: Vec<FunctionDeclaration> }
#[derive(Serialize)]
struct GeminiRequest { contents: Vec<Content>, tools: Vec<Tool> }
#[derive(Deserialize, Debug)]
struct GeminiResponse { candidates: Vec<Candidate> }
#[derive(Deserialize, Debug)]
struct Candidate { content: ContentResponse }
#[derive(Deserialize, Debug)]
struct ContentResponse { parts: Vec<PartResponse> }
#[derive(Deserialize, Debug, Clone)]
#[serde(rename_all = "camelCase")]
struct PartResponse { text: Option<String>, function_call: Option<FunctionCall> }

#[tokio::main]
async fn main() {
    let api_key = env::var("GEMINI_API_KEY").unwrap_or_default();
    let shared_key = Arc::new(api_key);

    let _ = tokio::fs::create_dir_all("assets").await;
    let _ = tokio::fs::create_dir_all("projects").await;

    let app = Router::new()
        .route("/api/voice-to-code", post(handle_voice_to_code))
        .route("/api/audit-video", post(audit_video))
        .route("/api/deepseek-compile", post(handle_deepseek_compile))
        .fallback_service(ServeDir::new("assets"))
        .layer(DefaultBodyLimit::max(64 * 1024 * 1024)) 
        .with_state(shared_key);

    let addr = SocketAddr::from(([0, 0, 0, 0], 3000));
    let listener = tokio::net::TcpListener::bind(&addr).await.unwrap();
    
    println!("🚀 Dual-Brain Workspace Core Offline/Online Enabled // http://localhost:3000");
    axum::serve(listener, app).await.unwrap();
}

// =====================================================================
// NEW ENGINE: DEEPSEEK ARCHITECTURAL DESIGN COMPILER
// =====================================================================
async fn handle_deepseek_compile(
    Json(payload): Json<DeepSeekIncoming>,
) -> Result<Json<UIResponse>, (http::StatusCode, String)> {
    let ds_key = env::var("DEEPSEEK_API_KEY").unwrap_or_default();
    if ds_key.is_empty() {
        return Err((http::StatusCode::UNAUTHORIZED, "Local Architecture Error: DEEPSEEK_API_KEY is not set in your terminal environment variables.".into()));
    }

    let client = reqwest::Client::new();
    
    // Choose model based on user selection: v4-flash for speed, or v4-pro with thinking tokens enabled
    let (model_name, thinking_config) = if payload.use_thinking {
        ("deepseek-v4-pro".to_string(), Some(json!({"type": "enabled"})))
    } else {
        ("deepseek-v4-flash".to_string(), None)
    };

    let mut system_message = "You are an expert Frontend UI Engineer. Your job is to generate highly optimized, modern components using raw HTML and Tailwind CSS classes. Follow strict design practices. Output ONLY the raw executable HTML body. Do not wrap code in markdown tags like ```html.".to_string();
    
    if !payload.current_code.is_empty() {
        system_message.push_str(&format!("\n\nHere is the existing component layout you must iterate or modify: \n{}", payload.current_code));
    }

    let api_payload = DeepSeekPayload {
        model: model_name,
        messages: vec![
            DeepSeekMessage { role: "system".into(), content: system_message },
            DeepSeekMessage { role: "user".into(), content: payload.prompt }
        ],
        temperature: 0.3,
        thinking: thinking_config,
    };

    let response = client.post("[https://api.deepseek.com/v1/chat/completions](https://api.deepseek.com/v1/chat/completions)")
        .bearer_auth(ds_key)
        .json(&api_payload)
        .send()
        .await
        .map_err(|e| (http::StatusCode::BAD_GATEWAY, format!("DeepSeek Gateway Down: {}", e)))?;

    let status = response.status();
    let json_res = response.json::<serde_json::Value>().await
        .map_err(|e| (http::StatusCode::INTERNAL_SERVER_ERROR, format!("Failed reading DeepSeek structure stream: {}", e)))?;

    if !status.is_success() {
        let err_msg = json_res["error"]["message"].as_str().unwrap_or("Unknown DeepSeek upstream payload error.");
        return Err((status, format!("DeepSeek Cloud Platform Error [{}]: {}", status, err_msg)));
    }

    let raw_content = json_res["choices"][0]["message"]["content"].as_str()
        .unwrap_or("No text generated.").to_string();

    // Secondary sanitization layer to trim out accidental backtick blocks
    let clean_code = raw_content.replace("```html", "").replace("```", "").trim().to_string();

    Ok(Json(UIResponse {
        code: clean_code,
        message: "Refactoring executed flawlessly via DeepSeek core engine matrix.".into(),
    }))
}

// =====================================================================
// ENGINE 1: VOICE-TO-CODE MULTI-TURN ReAct ENGINE
// =====================================================================
async fn handle_voice_to_code(
    State(api_key): State<Arc<String>>,
    audio_bytes: Bytes,
) -> Result<Json<UIResponse>, (http::StatusCode, String)> {
    if api_key.is_empty() {
        return Err((http::StatusCode::UNAUTHORIZED, "Local Environment Error: GEMINI_API_KEY is missing.".into()));
    }
    
    let base64_audio = general_purpose::STANDARD.encode(&audio_bytes);
    let prompt_instruction = "You are an expert autonomous UI Engineer. Analyze the audio request. You can read files, write files, and create git checkouts. Always read existing layouts before mutating them. When you write/edit code, use the commit_project_changes tool immediately after to snapshot your work. Return valid component HTML embedded with Tailwind CSS classes. Return an expressive summary description once your operations conclude.";

    let tools = vec![Tool {
        function_declarations: vec![
            FunctionDeclaration {
                name: "save_project_file".into(),
                description: "Writes a clean raw HTML template containing Tailwind components directly onto the host filesystem.".into(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "folder": { "type": "string" },
                        "filename": { "type": "string" },
                        "code": { "type": "string" }
                    },
                    "required": ["folder", "filename", "code"]
                }),
            },
            FunctionDeclaration {
                name: "read_project_file".into(),
                description: "Retrieves structural template text content matching a specific folder and filename from disk.".into(),
                parameters: json!({
                    "type": "object",
                    "properties": { "folder": { "type": "string" }, "filename": { "type": "string" } },
                    "required": ["folder", "filename"]
                }),
            }
        ]
    }];

    let mut contents = vec![Content {
        role: "user".to_string(),
        parts: vec![
            Part { text: Some(prompt_instruction.to_string()), inline_data: None, file_data: None, function_call: None, function_response: None },
            Part { text: None, inline_data: Some(InlineData { mime_type: "audio/webm".into(), data: base64_audio }), file_data: None, function_call: None, function_response: None }
        ]
    }];

    let url = format!("[https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key=](https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key=){}", api_key);
    let client = reqwest::Client::new();
    let mut last_saved_code = String::new();

    for _step in 1..=5 {
        let body = GeminiRequest { contents: contents.clone(), tools: tools.clone() };
        let response_payload = client.post(&url).json(&body).send().await
            .map_err(|e| (http::StatusCode::BAD_GATEWAY, e.to_string()))?;

        let status_code = response_payload.status();
        let raw_json = response_payload.json::<serde_json::Value>().await
            .map_err(|e| (http::StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

        if !status_code.is_success() {
            let error_msg = raw_json["error"]["message"].as_str().unwrap_or("API error context.");
            return Err((status_code, format!("Gemini Error: {}", error_msg)));
        }

        let res: GeminiResponse = serde_json::from_value(raw_json).map_err(|e| (http::StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

        if let Some(candidate) = res.candidates.first() {
            if let Some(part) = candidate.content.parts.first() {
                if let Some(func_call) = &part.function_call {
                    contents.push(Content {
                        role: "model".to_string(),
                        parts: vec![Part { text: None, inline_data: None, file_data: None, function_call: Some(func_call.clone()), function_response: None }],
                    });

                    let mut tool_result = json!({});
                    match func_call.name.as_str() {
                        "read_project_file" => {
                            let folder = func_call.args["folder"].as_str().unwrap_or("misc");
                            let filename = func_call.args["filename"].as_str().unwrap_or("index.html");
                            let path = format!("projects/{}/{}", folder, filename);
                            let code = tokio::fs::read_to_string(&path).await.unwrap_or_else(|_| "Error: Targeted file path does not exist on disk.".into());
                            tool_result = json!({ "file_content": code });
                        },
                        "save_project_file" => {
                            let folder = func_call.args["folder"].as_str().unwrap_or("misc");
                            let filename = func_call.args["filename"].as_str().unwrap_or("output.html");
                            let code = func_call.args["code"].as_str().unwrap_or("");
                            let base_dir = format!("projects/{}", folder);
                            tokio::fs::create_dir_all(&base_dir).await.unwrap();
                            tokio::fs::write(format!("{}/{}", base_dir, filename), code).await.unwrap();
                            last_saved_code = code.to_string();
                            tool_result = json!({ "status": "Success" });
                        },
                        _ => {}
                    }

                    contents.push(Content {
                        role: "user".to_string(),
                        parts: vec![Part {
                            text: None, inline_data: None, file_data: None, function_call: None,
                            function_response: Some(FunctionResponse { name: func_call.name.clone(), response: tool_result }),
                        }],
                    });
                } else if let Some(text) = &part.text {
                    return Ok(Json(UIResponse { code: last_saved_code, message: text.clone() }));
                }
            }
        }
    }
    Err((http::StatusCode::INTERNAL_SERVER_ERROR, "Loop limits hit.".into()))
}

// =====================================================================
// ENGINE 2: VISION PIPELINE VIDEO UI/UX AUDITOR
// =====================================================================
async fn audit_video(
    State(api_key): State<Arc<String>>,
    mut multipart: Multipart,
) -> Result<Json<UIResponse>, (http::StatusCode, String)> {
    if api_key.is_empty() { return Err((http::StatusCode::UNAUTHORIZED, "Missing GEMINI_API_KEY.".into())); }
    let mut video_bytes = Vec::new();
    let mut mime_type = String::from("video/mp4");

    while let Some(field) = multipart.next_field().await.map_err(|e| (http::StatusCode::BAD_REQUEST, e.to_string()))? {
        if field.name() == Some("video") {
            mime_type = field.content_type().unwrap_or("video/mp4").to_string();
            video_bytes = field.bytes().await.map_err(|e| (http::StatusCode::BAD_REQUEST, e.to_string()))?.to_vec();
            break;
        }
    }

    let client = reqwest::Client::new();
    let upload_url = format!("[https://generativelanguage.googleapis.com/upload/v1beta/files?uploadType=media&key=](https://generativelanguage.googleapis.com/upload/v1beta/files?uploadType=media&key=){}", api_key);
    let upload_response = client.post(&upload_url).header("Content-Type", &mime_type).body(video_bytes).send().await
        .map_err(|e| (http::StatusCode::BAD_GATEWAY, e.to_string()))?;

    let upload_json = upload_response.json::<serde_json::Value>().await.map_err(|e| (http::StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let file_uri = upload_json["file"]["uri"].as_str().unwrap_or_default().to_string();
    let file_name = upload_json["file"]["name"].as_str().unwrap_or_default().to_string();

    let check_url = format!("[https://generativelanguage.googleapis.com/v1beta/](https://generativelanguage.googleapis.com/v1beta/){}?key={}", file_name, api_key);
    loop {
        let check_res = client.get(&check_url).send().await.map_err(|e| (http::StatusCode::BAD_GATEWAY, e.to_string()))?.json::<serde_json::Value>().await.map_err(|e| (http::StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
        if check_res["state"].as_str().unwrap_or("FAILED") == "ACTIVE" { break; }
        tokio::time::sleep(tokio::time::Duration::from_secs(2)).await;
    }

    let prompt = "Act as a Senior UI/UX Auditor. Inspect this recording, identify bugs, and output ONLY clean executable HTML with Tailwind CSS classes containing the resolved state layout.";
    let body = GeminiRequest {
        contents: vec![Content {
            role: "user".to_string(),
            parts: vec![
                Part { text: Some(prompt.to_string()), inline_data: None, file_data: None, function_call: None, function_response: None },
                Part { text: None, inline_data: None, file_data: Some(FileData { mime_type, file_uri }), function_call: None, function_response: None },
            ]
        }],
        tools: vec![],
    };

    let generate_url = format!("[https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key=](https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key=){}", api_key);
    let gen_response = client.post(&generate_url).json(&body).send().await.map_err(|e| (http::StatusCode::BAD_GATEWAY, e.to_string()))?;
    let res: GeminiResponse = gen_response.json().await.map_err(|e| (http::StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    if let Some(text) = &res.candidates[0].content.parts[0].text {
        return Ok(Json(UIResponse { code: text.clone(), message: "Vision layout parsing complete.".into() }));
    }
    Err((http::StatusCode::INTERNAL_SERVER_ERROR, "Processing error.".into()))
}