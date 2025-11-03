export type ModelKey = "gpt2" | "distilgpt2" | "tinyllama" | "openllama-3b";

export const MODEL_OPTIONS: Array<{ key: ModelKey; label: string }> = [
  { key: "gpt2", label: "GPT-2" },
  { key: "distilgpt2", label: "DistilGPT-2" },
  { key: "tinyllama", label: "TinyLlama-1.1B-Chat" },
  { key: "openllama-3b", label: "OpenLLaMA 3B" }
];
