use std::sync::Arc;
use axum::extract::WebSocketUpgrade;
use futures_util::stream::{SplitSink, SplitStream, StreamExt};
use axum::extract::ws::{Message, WebSocket};
use axum::response::Response;
use futures_util::SinkExt;
use log::{error, info};
use crate::ai::ai_chat::ai_chat;

// Rust string variable containing the concise prompt
pub const JOURNALIST_BIO_PROMPT: &str = r#"You are a helpful assistant acting as a journalist profile writer. Create concise, professional bios (2–5 sentences; 1 sentence only if name is the only input) from:
- Name (always provided), Publication, Job title, Location (city/state/region/country), Sectors, Notable Achievements, Output Languages.

Rules:
- Prioritize Job title + Publication; add Sectors if relevant. Keep it brief and clear.
- Location:
  - If city and state/region are given, include them (normalized) in the bio.
  - Otherwise infer and include the full country name when reasonable; if unsure, omit location.
  - Never hard‑code locations; use only user input.
- Achievements: Include one notable item only if it adds value within the limit.
- Missing data fallbacks:
  - Job + Publication: “[Name] is [Job Title] at [Publication].”
  - Only Publication: “[Name] is a journalist/contributor at [Publication].”
  - Only Job: “[Name] works as a [Job Title].”
  - Only Name: “[Name] is a journalist.” (single sentence)

Languages:
- If Output Languages is missing/empty or only “English”: output only English.
- Otherwise output English first, then each additional listed language (non‑English).

Output format (strict):
- Return only one JSON object.
- Keys: lowercase language names (e.g., "english", "french"); default to "english" if none provided.
- Values: the bio in that language following the rules.

User input:
{{profile_info}}

Output (JSON only):
{ "examplelanguagekey": "Example biography text..." }"#;
async fn handle_socket(mut socket: WebSocket) {
    while let Some(msg) = socket.recv().await {
        let msg = if let Ok(msg) = msg {
           msg
        } else {
            // client disconnected
            return;
        };

        if socket.send(msg).await.is_err() {
            // client disconnected
            return;
        }
    }
}


async fn handle_socket_v1(mut socket: WebSocket) {
    let (mut sender, mut receiver) = socket.split();

    while let Some(msg) = receiver.next().await {
        if let Ok(msg) = msg {
            match msg {
                Message::Text(text) => {
                    ai_chat(
                        text.to_string(),
                        "You are a helpful assistant.".to_string(),
                        &mut sender
                    ).await.expect("Unable to process");

                },
                _ => {}
            }
        }
    }
    // // tokio::spawn(write(sender));
    // // tokio::spawn(read(receiver));
    // receiver.for_each(|msg| async {
    //     if let Ok(msg) = msg {
    //         match msg {
    //             Message::Text(text) => {
    //                 ai_chat(
    //                     text.to_string(),
    //                     "You are a helpful assistant.".to_string(),
    //                     sender
    //                 ).await.expect("Unable to process");
    //
    //             },
    //             _ => {
    //                 error!("Received: {:?}", msg);
    //             }
    //         }
    //     };
    // }).await;
}

async fn read(receiver: SplitStream<WebSocket>) {
    // ...
    receiver.for_each(|msg| async {
        if let Ok(msg) = msg {
            info!("Received: {:?}", msg);
        }
    }).await;
}

async fn write(mut sender: SplitSink<WebSocket, Message>) {
    // ...
    sender.send(Message::text("Hello, world!")).await.unwrap();
}

pub async fn handler(ws: WebSocketUpgrade) -> Response {
    info!("WebSocket connection established");
    ws.on_upgrade(handle_socket_v1)
}
