const state = document.getElementById('feature-dictionary-state');
const container = document.getElementById('feature-dictionary-table');
fetch('/api/features').then(async (response) => { const body = await response.json(); if (!response.ok) throw new Error(body.error || response.statusText); return body; }).then(({ features }) => {
    const table = document.createElement('table'); table.innerHTML = '<thead><tr><th>Feature</th><th>Definition</th><th>Known at</th><th>Point-in-time</th><th>Deployability</th><th>Operators</th><th>Source</th></tr></thead>';
    const body = document.createElement('tbody'); features.forEach((feature) => { const row = document.createElement('tr'); [ `${feature.category} · ${feature.label} (${feature.id})`, feature.description, feature.known_at, feature.point_in_time ? 'Yes' : 'No', feature.deployability, feature.allowed_operators.join(', '), feature.source ].forEach((value) => { const cell = document.createElement('td'); cell.textContent = value; row.append(cell); }); body.append(row); }); table.append(body); container.append(table); state.hidden = true; container.hidden = false;
}).catch((error) => { state.textContent = error.message; });
