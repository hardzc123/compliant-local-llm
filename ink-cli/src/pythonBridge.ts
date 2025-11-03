import { spawn } from "node:child_process";
import path from "node:path";
import { fileURLToPath } from "node:url";

import type { ModelKey } from "./models.js";

export interface ChatMessage {
  role: "user" | "assistant" | "system";
  content: string;
}

export interface ChatResponse {
  response: string;
  generated_token_ids: number[];
}

export interface ChatRequest {
  history: ChatMessage[];
  model: ModelKey;
  device?: string;
  maxNewTokens?: number;
  temperature?: number;
  topP?: number;
  modelsRoot?: string;
}

export async function runChat(request: ChatRequest): Promise<ChatResponse> {
  const scriptPath = fileURLToPath(new URL("../../scripts/chat_json.py", import.meta.url));
  const scriptsDir = path.dirname(scriptPath);
  const repoRoot = path.resolve(scriptsDir, "..");
  const defaultModelsRoot = path.resolve(repoRoot, "models");

  const args = [
    scriptPath,
    "--model",
    request.model,
    "--max-new-tokens",
    String(request.maxNewTokens ?? 128),
    "--temperature",
    String(request.temperature ?? 0.8),
    "--top-p",
    String(request.topP ?? 0.95)
  ];

  if (request.device) {
    args.push("--device", request.device);
  }
  const modelsRoot = request.modelsRoot ?? defaultModelsRoot;
  args.push("--models-root", modelsRoot);

  return new Promise<ChatResponse>((resolve, reject) => {
    const pythonPath = [repoRoot, process.env.PYTHONPATH].filter(Boolean).join(path.delimiter);
    const subprocess = spawn("python", args, {
      stdio: ["pipe", "pipe", "pipe"],
      cwd: repoRoot,
      env: {
        ...process.env,
        PYTHONPATH: pythonPath
      }
    });

    const chunks: Buffer[] = [];
    const errors: Buffer[] = [];

    subprocess.stdout.on("data", (data: Buffer) => {
      chunks.push(data);
    });
    subprocess.stderr.on("data", (data: Buffer) => {
      errors.push(data);
    });

    subprocess.on("error", (err) => {
      reject(err);
    });

    subprocess.on("close", (code) => {
      if (code !== 0) {
        const message = Buffer.concat(errors).toString() || `Python exited with code ${code}`;
        reject(new Error(message));
        return;
      }
      try {
        const jsonText = Buffer.concat(chunks).toString().trim();
        const payload = JSON.parse(jsonText) as ChatResponse;
        resolve(payload);
      } catch (err) {
        reject(err);
      }
    });

    const payload = JSON.stringify({
      history: request.history
    });
    subprocess.stdin.write(payload);
    subprocess.stdin.end();
  });
}
