export function readQuery(search = window.location.search) {
    return Object.fromEntries(new URLSearchParams(search).entries());
}

export function writeQuery(values, { replace = true } = {}) {
    const url = new URL(window.location.href);
    for (const [key, value] of Object.entries(values)) {
        if (Array.isArray(value)) {
            // Repeated parameter: key=a&key=b
            url.searchParams.delete(key);
            value.filter((item) => item !== null && item !== undefined && item !== '').forEach((item) => url.searchParams.append(key, String(item)));
        } else if (value === null || value === undefined || value === '') {
            url.searchParams.delete(key);
        } else {
            url.searchParams.set(key, String(value));
        }
    }
    // A push that would not change the address adds no history entry.
    if (replace || url.href !== window.location.href) window.history[replace ? 'replaceState' : 'pushState']({}, '', url);
    return url;
}
