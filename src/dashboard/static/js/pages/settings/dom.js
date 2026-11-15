// Small DOM helpers shared by the Settings sections. Every value goes in through textContent (names are user-supplied).

export function el(tag, className = '', text = null) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== null && text !== undefined) node.textContent = text;
    return node;
}

export const byId = (id) => document.getElementById(id);
export const money = (value) => (value === null || value === undefined ? '—' : `$${Number(value).toLocaleString('en-US')}`);
export const count = (value) => (value === null || value === undefined ? '—' : Number(value).toLocaleString('en-US'));

export function setStatus(node, message, tone = '') {
    node.hidden = !message;
    node.textContent = message || '';
    node.dataset.tone = tone;
}

/** A table from header labels and rows of cells (strings or Nodes). */
export function table(headers, rows, { empty = 'Nothing to show.', className = '' } = {}) {
    const element = el('table', className);
    const head = el('thead');
    const headRow = el('tr');
    headers.forEach((header) => headRow.append(el('th', '', header)));
    head.append(headRow);
    const body = el('tbody');
    if (!rows.length) {
        const row = el('tr');
        const cell = el('td', '', empty);
        cell.colSpan = headers.length;
        row.append(cell);
        body.append(row);
    }
    rows.forEach((cells) => {
        const row = el('tr');
        cells.forEach((cell) => {
            const td = el('td');
            if (cell instanceof Node) td.append(cell);
            else td.textContent = cell === null || cell === undefined || cell === '' ? '—' : String(cell);
            row.append(td);
        });
        body.append(row);
    });
    element.append(head, body);
    return element;
}

export function link(label, href, className = 'btn btn-secondary btn-sm') {
    const anchor = el('a', className, label);
    anchor.href = href;
    return anchor;
}

export function button(label, onClick, className = 'btn btn-secondary btn-sm') {
    const node = el('button', className, label);
    node.type = 'button';
    node.addEventListener('click', onClick);
    return node;
}

/** Key / value facts as a definition list. */
export function facts(pairs) {
    const list = el('dl', 'settings-facts');
    pairs.forEach(([label, value]) => {
        const row = el('div');
        const term = el('dt', '', label);
        const detail = el('dd');
        if (value instanceof Node) detail.append(value);
        else detail.textContent = value === null || value === undefined || value === '' ? '—' : String(value);
        row.append(term, detail);
        list.append(row);
    });
    return list;
}
