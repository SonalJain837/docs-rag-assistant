export interface DocumentItem {
  id: number;
  name: string;
  chunk_count: number;
  created_at: string;
}

export interface Source {
  number: number;
  document: string;
  heading: string;
  page: number | null;
  excerpt: string;
}

export interface Answer {
  answer: string;
  grounded: boolean;
  sources: Source[];
}

async function request<T>(apiKey: string, path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  headers.set("X-API-Key", apiKey);
  const response = await fetch(`/api${path}`, { ...init, headers });
  if (!response.ok) {
    const body: { detail?: unknown } = await response.json().catch(() => ({}));
    throw new Error(typeof body.detail === "string" ? body.detail : "The request failed");
  }
  return response.status === 204 ? (undefined as T) : response.json();
}

export function createApi(apiKey: string) {
  return {
    listDocuments: () => request<DocumentItem[]>(apiKey, "/documents"),
    uploadDocument: (file: File) => {
      const body = new FormData();
      body.append("file", file);
      return request<{ id: number }>(apiKey, "/documents", { method: "POST", body });
    },
    deleteDocument: (id: number) =>
      request<void>(apiKey, `/documents/${id}`, { method: "DELETE" }),
    ask: (question: string) =>
      request<Answer>(apiKey, "/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question }),
      }),
  };
}
