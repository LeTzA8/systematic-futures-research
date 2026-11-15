export class ApiError extends Error {
    constructor(message, response, payload = null) {
        super(message);
        this.name = 'ApiError';
        this.response = response;
        this.payload = payload;
    }
}

export async function fetchJson(input, init = {}) {
    const headers = new Headers(init.headers || {});
    if (!headers.has('Accept')) headers.set('Accept', 'application/json');
    // A string body is JSON here. Without this fetch sends text/plain, and Flask's request.get_json() then ignores the
    // body entirely, so the server would silently run on its defaults instead of what the page sent.
    if (typeof init.body === 'string' && !headers.has('Content-Type')) headers.set('Content-Type', 'application/json');

    const response = await fetch(input, { ...init, headers });
    const payload = await response.json().catch(() => null);
    if (!response.ok) {
        const message = payload && payload.error
            ? payload.error
            : `Request failed with status ${response.status}`;
        throw new ApiError(message, response, payload);
    }
    return payload;
}
