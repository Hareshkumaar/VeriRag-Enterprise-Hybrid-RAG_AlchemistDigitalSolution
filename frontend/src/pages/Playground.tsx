import React from "react";
import { ChatResponse, DocumentItem } from "../api";
import { Chat, ChatTurn } from "../components/Chat";

interface PlaygroundProps {
  documents: DocumentItem[];
  turns: ChatTurn[];
  setTurns: React.Dispatch<React.SetStateAction<ChatTurn[]>>;
  onLastResponse: (resp: ChatResponse) => void;
}

export function Playground({ documents, turns, setTurns, onLastResponse }: PlaygroundProps) {
  return (
    <Chat
      documents={documents}
      turns={turns}
      setTurns={setTurns}
      onLastResponse={onLastResponse}
    />
  );
}
