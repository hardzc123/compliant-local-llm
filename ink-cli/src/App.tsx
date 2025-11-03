import React, { useCallback, useEffect, useMemo, useState } from "react";
import { Box, Text, useApp, useInput } from "ink";
import TextInput from "ink-text-input";

import { MODEL_OPTIONS, type ModelKey } from "./models.js";
import type { ChatMessage } from "./pythonBridge.js";
import { runChat } from "./pythonBridge.js";

type Mode = "menu" | "chat";

export function App(): JSX.Element {
  const [mode, setMode] = useState<Mode>("menu");
  const [selectedIndex, setSelectedIndex] = useState(0);
  const [activeModel, setActiveModel] = useState<ModelKey | null>(null);
  const [inputValue, setInputValue] = useState("");
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | undefined>();
  const [status, setStatus] = useState<string>("Use ↑/↓ to choose a model, Enter to start. Ctrl+C exits.");

  const submitPrompt = useCallback(
    async (prompt: string) => {
      if (!activeModel) {
        return;
      }
      const trimmed = prompt.trim();
      if (!trimmed || loading) {
        return;
      }
      setLoading(true);
      setError(undefined);

      const history = [...messages, { role: "user", content: trimmed } as ChatMessage];
      setMessages(history);

      try {
        const result = await runChat({
          history,
          model: activeModel,
          maxNewTokens: 128,
          temperature: 0.8,
          topP: 0.95
        });
        setMessages([
          ...history,
          {
            role: "assistant",
            content: result.response
          }
        ]);
        setStatus(`Generated ${result.generated_token_ids.length} tokens using ${activeModel}. Press Esc to return to menu.`);
      } catch (err) {
        setError(err instanceof Error ? err.message : String(err));
        setStatus("Generation failed; check error below.");
      } finally {
        setLoading(false);
      }
    },
    [activeModel, loading, messages]
  );

  const { exit } = useApp();

  const selectedModel = useMemo(() => MODEL_OPTIONS[selectedIndex], [selectedIndex]);

  const enterChat = useCallback(
    (modelKey: ModelKey) => {
      setActiveModel(modelKey);
      setMessages([]);
      setError(undefined);
      setInputValue("");
      setMode("chat");
      setStatus(`Ready with model ${modelKey}. Press Esc to return to menu.`);
    },
    []
  );

  const returnToMenu = useCallback(() => {
    setMode("menu");
    setActiveModel(null);
    setMessages([]);
    setInputValue("");
    setError(undefined);
    setLoading(false);
    setStatus("Use ↑/↓ to choose a model, Enter to start. Ctrl+C exits.");
  }, []);

  useInput((input, key) => {
    if (key.ctrl && input === "c") {
      exit();
      return;
    }

    if (mode === "menu") {
      if (key.upArrow) {
        setSelectedIndex((prev) => (prev - 1 + MODEL_OPTIONS.length) % MODEL_OPTIONS.length);
        return;
      }
      if (key.downArrow) {
        setSelectedIndex((prev) => (prev + 1) % MODEL_OPTIONS.length);
        return;
      }
      if (key.return) {
        enterChat(selectedModel.key);
        return;
      }
      if (key.escape) {
        exit();
      }
      return;
    }

    if (mode === "chat" && key.escape) {
      returnToMenu();
    }
  });

  useEffect(() => {
    if (mode === "menu") {
      setStatus("Use ↑/↓ to choose a model, Enter to start. Ctrl+C exits.");
    }
  }, [mode]);

  return (
    <Box flexDirection="column" gap={1}>
      <Box flexDirection="column">
        <Text color="cyan">Local LLM Chat</Text>
        <Text>{status}</Text>
      </Box>

      {mode === "menu" ? (
        <Box flexDirection="column" borderStyle="round" padding={1}>
          {MODEL_OPTIONS.map(({ key, label }, idx) => {
            const isSelected = idx === selectedIndex;
            return (
              <Text key={key} color={isSelected ? "green" : undefined}>
                {isSelected ? "> " : "  "}
                {label} <Text dimColor>({key})</Text>
              </Text>
            );
          })}
          <Box marginTop={1}>
            <Text dimColor>Enter starts chat · Esc exits · Ctrl+C quits</Text>
          </Box>
        </Box>
      ) : (
        <>
          <Text>
            Model: <Text color="green">{activeModel}</Text> (Esc returns to menu)
          </Text>

          <Box flexDirection="column" borderStyle="round" padding={1} height={12} overflow="hidden">
            {messages.length === 0 ? (
              <Text dimColor>No messages yet. Ask something!</Text>
            ) : (
              messages.map((msg, idx) => (
                <Text key={idx}>
                  <Text color={msg.role === "user" ? "yellow" : "magenta"}>{msg.role.toUpperCase()}</Text>
                  <Text>: {msg.content}</Text>
                </Text>
              ))
            )}
          </Box>

          {error && (
            <Box borderStyle="classic" padding={1}>
              <Text color="red">{error}</Text>
            </Box>
          )}

          <Box>
            <Text color="yellow">You: </Text>
            <TextInput
              value={inputValue}
              onChange={setInputValue}
              onSubmit={(value) => {
                submitPrompt(value);
                setInputValue("");
              }}
              placeholder="Type a prompt and press Enter"
              showCursor
            />
          </Box>
        </>
      )}
    </Box>
  );
}

export default App;
