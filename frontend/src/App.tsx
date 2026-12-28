import { type FormEvent, useCallback, useEffect, useMemo, useState } from "react";
import { type Answer, createApi, type DocumentItem } from "./api";

interface Exchange {
  id: number;
  question: string;
  answer?: Answer;
  error?: string;
}

const message = (error: unknown) => (error instanceof Error ? error.message : "Something failed");

export function App() {
  const [apiKey, setApiKey] = useState("local-dev-key");
  const api = useMemo(() => createApi(apiKey), [apiKey]);
  const [documents, setDocuments] = useState<DocumentItem[]>([]);
  const [exchanges, setExchanges] = useState<Exchange[]>([]);
  const [question, setQuestion] = useState("");
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState("");
  const waiting = exchanges.some((item) => !item.answer && !item.error);

  const refresh = useCallback(async () => setDocuments(await api.listDocuments()), [api]);

  useEffect(() => {
    let current = true;
    api
      .listDocuments()
      .then((items) => {
        if (!current) return;
        setDocuments(items);
        setError("");
      })
      .catch((reason: unknown) => {
        if (!current) return;
        setDocuments([]);
        setError(message(reason));
      });
    return () => {
      current = false;
    };
  }, [api]);

  async function run(action: () => Promise<unknown>) {
    setError("");
    try {
      await action();
    } catch (reason) {
      setError(message(reason));
    }
  }

  async function upload(files: File[]) {
    setUploading(true);
    await run(async () => {
      try {
        for (const file of files) await api.uploadDocument(file);
      } finally {
        await refresh();
      }
    });
    setUploading(false);
  }

  async function ask(event: FormEvent) {
    event.preventDefault();
    const text = question.trim();
    if (text.length < 3 || waiting) return;
    const id = Date.now();
    setQuestion("");
    setExchanges((items) => [...items, { id, question: text }]);
    const result: Partial<Exchange> = await api
      .ask(text)
      .then((answer) => ({ answer }))
      .catch((reason: unknown) => ({ error: message(reason) }));
    setExchanges((items) => items.map((item) => (item.id === id ? { ...item, ...result } : item)));
  }

  return (
    <div className="layout">
      <aside>
        <h1>Docs Assistant</h1>
        <label className="upload">
          {uploading ? "Uploading..." : "Add documents"}
          <input
            type="file"
            multiple
            accept=".pdf,.md,.txt"
            disabled={uploading}
            onChange={(event) => {
              const files = Array.from(event.target.files ?? []);
              event.target.value = "";
              if (files.length) void upload(files);
            }}
          />
        </label>
        {error && (
          <p className="error" role="alert">
            {error}
          </p>
        )}
        <h2>Documents</h2>
        {documents.length === 0 && <p className="muted">PDF, Markdown or text files.</p>}
        <ul className="documents">
          {documents.map((item) => (
            <li key={item.id}>
              <div>
                <strong>{item.name}</strong>
                <span className="muted">{item.chunk_count} passages</span>
              </div>
              <button
                type="button"
                aria-label={`Delete ${item.name}`}
                onClick={() =>
                  void run(async () => {
                    await api.deleteDocument(item.id);
                    await refresh();
                  })
                }
              >
                Delete
              </button>
            </li>
          ))}
        </ul>
        <label className="key">
          Workspace key
          <input
            type="password"
            autoComplete="off"
            value={apiKey}
            onChange={(event) => setApiKey(event.target.value)}
          />
        </label>
      </aside>

      <main>
        <div className="conversation" aria-live="polite">
          {exchanges.length === 0 && (
            <div className="empty">
              <h2>Ask your documents</h2>
              <p>Every answer links to the passage it came from. If it isn't there, you're told.</p>
            </div>
          )}
          {exchanges.map((item) => (
            <article key={item.id}>
              <h3>{item.question}</h3>
              {item.error && <p className="error">{item.error}</p>}
              {!item.answer && !item.error && <p className="muted">Searching...</p>}
              {item.answer && <AnswerView answer={item.answer} exchange={item.id} />}
            </article>
          ))}
        </div>
        <form onSubmit={(event) => void ask(event)}>
          <input
            aria-label="Question"
            placeholder="Ask a question about your documents"
            maxLength={500}
            value={question}
            onChange={(event) => setQuestion(event.target.value)}
          />
          <button type="submit" disabled={waiting || question.trim().length < 3}>
            Ask
          </button>
        </form>
      </main>
    </div>
  );
}

function AnswerView({ answer, exchange }: { answer: Answer; exchange: number }) {
  const parts = answer.answer.split(/(\[\d+\])/);
  return (
    <>
      <p className={answer.grounded ? "answer" : "answer not-found"}>
        {parts.map((part, index) => {
          const number = /^\[(\d+)\]$/.exec(part)?.[1];
          return number ? (
            <a key={index} href={`#source-${exchange}-${number}`} className="citation">
              {number}
            </a>
          ) : (
            part
          );
        })}
      </p>
      <ol className="sources">
        {answer.sources.map((source) => (
          <li key={source.number} id={`source-${exchange}-${source.number}`}>
            <span className="citation">{source.number}</span>
            <div>
              <strong>{source.document}</strong>
              <span className="muted">
                {[source.heading, source.page && `page ${source.page}`].filter(Boolean).join(", ")}
              </span>
              <p>{source.excerpt}</p>
            </div>
          </li>
        ))}
      </ol>
    </>
  );
}
