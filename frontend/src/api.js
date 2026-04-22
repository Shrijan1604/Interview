const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || "http://localhost:8000").replace(/\/$/, "");
const REQUEST_TIMEOUT_MS = 30000;

function parseErrorBody(raw) {
  if (!raw) {
    return null;
  }
  try {
    return JSON.parse(raw);
  } catch {
    return null;
  }
}

function normalizeErrorDetail(detail) {
  if (!detail) {
    return null;
  }

  if (Array.isArray(detail)) {
    const messages = detail
      .map((item) => {
        if (!item || typeof item !== "object") {
          return null;
        }
        const field = Array.isArray(item.loc) ? item.loc.slice(1).join(".") : "";
        const message = item.msg || item.message || "Invalid request";
        return field ? `${field}: ${message}` : message;
      })
      .filter(Boolean);
    return messages.length ? messages.join("; ") : "Invalid request";
  }

  if (typeof detail === "object") {
    return detail.message || JSON.stringify(detail);
  }

  return String(detail);
}

async function request(path, options = {}) {
  const controller = new AbortController();
  const useNativeTimeout = typeof AbortSignal !== "undefined" && typeof AbortSignal.timeout === "function";
  const signal = useNativeTimeout ? AbortSignal.timeout(REQUEST_TIMEOUT_MS) : controller.signal;
  const timeoutId = useNativeTimeout ? null : setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
  const url = `${API_BASE_URL}${path}`;

  try {
    const response = await fetch(url, {
      method: options.method || "GET",
      headers: {
        "Content-Type": "application/json",
        ...(options.headers || {})
      },
      body: options.body,
      signal,
      mode: "cors"
    });

    const raw = await response.text();
    const data = parseErrorBody(raw);

    if (!response.ok) {
      const detail =
        normalizeErrorDetail(data && (data.detail || data.message)) ||
        `HTTP ${response.status}: ${response.statusText || "Request failed"}`;
      console.error("[API] HTTP error", {
        url,
        method: options.method || "GET",
        status: response.status,
        statusText: response.statusText,
        body: raw
      });
      throw new Error(detail);
    }

    if (!raw) {
      return {};
    }
    return data || { message: raw };
  } catch (error) {
    if (error.name === "AbortError") {
      throw new Error(`Request timeout after ${REQUEST_TIMEOUT_MS / 1000}s for ${url}`);
    }

    if (error instanceof TypeError) {
      console.error("[API] Network error", {
        url,
        method: options.method || "GET",
        cause: error.message
      });
      throw new Error(
        `Network error: could not reach backend at ${API_BASE_URL}. Check backend server, URL, CORS, and protocol.`
      );
    }

    throw error;
  } finally {
    if (timeoutId !== null) {
      clearTimeout(timeoutId);
    }
  }
}

export async function generateQuestion(topic) {
  return request("/api/question", {
    method: "POST",
    body: JSON.stringify({ topic })
  });
}

export async function evaluateAnswer(sessionId, answer) {
  return request("/api/evaluate", {
    method: "POST",
    body: JSON.stringify({ session_id: sessionId, answer })
  });
}
