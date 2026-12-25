'use strict';

const state = { token: null, session: 'genie-' + Math.random().toString(36).slice(2), busy: false, calls: [] };

const $ = (id) => document.getElementById(id);
const setup = $('setup');
const log = $('log');
const chips = $('chips');
const composer = $('composer');

const SAMPLES = [
  'something spicy under 300 that arrives in 30 minutes, no peanuts',
  'get me a light jain lunch',
  'chicken biryani for two',
  'a dessert under 150'
];

function el(tag, cls, text) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined) n.textContent = text;
  return n;
}

function fmt(text) {
  const escaped = text.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  return escaped.replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>').replace(/\n/g, '<br>');
}

function addMessage(who, text) {  const row = el('div', 'msg ' + who);
  row.appendChild(el('div', 'who', who === 'user' ? 'You' : 'Genie'));
  const bubble = el('div', 'bubble', text);
  row.appendChild(bubble);
  log.appendChild(row);
  log.scrollTop = log.scrollHeight;
  return bubble;
}

function renderCart(cart) {
  const box = $('cart');
  box.classList.remove('empty');
  box.textContent = '';
  if (!cart || !cart.items || !cart.items.length) {
    box.textContent = 'Nothing yet.';
    box.classList.add('empty');
    return;
  }
  for (const item of cart.items) {
    const line = el('div', 'cartline');
    line.appendChild(el('span', null, item.qty + ' × ' + item.name));
    line.appendChild(el('span', 'muted', 'Rs ' + item.price * item.qty));
    box.appendChild(line);
  }
  const total = el('div', 'carttotal');
  total.appendChild(el('strong', null, 'Rs ' + cart.total));
  if (cart.eta_minutes) total.appendChild(el('span', 'muted', ' · about ' + cart.eta_minutes + ' min'));
  box.appendChild(total);
  if (cart.over_budget) {
    box.appendChild(el('div', 'warn', 'Over your Rs ' + cart.budget + ' budget'));
  }
  if (cart.needs_extra_confirmation) {
    box.appendChild(el('div', 'warn', 'Above Rs 2000: confirm the amount again'));
  }
}

function renderTrace(calls) {
  const box = $('trace');
  box.classList.remove('empty');
  box.textContent = '';
  if (!calls || !calls.length) {
    box.textContent = 'No tool calls in that turn.';
    box.classList.add('empty');
    return;
  }
  for (const call of calls) {
    const row = el('div', 'call');
    row.appendChild(el('span', 'code', call.tool));
    const args = call.args && Object.keys(call.args).length ? JSON.stringify(call.args) : '';
    if (args) row.appendChild(el('span', 'muted', args));
    const res = call.result || {};
    const verdict = res.ok === false ? (res.error || 'refused') : (res.count !== undefined ? res.count + ' results' : 'ok');
    row.appendChild(el('span', 'verdict ' + (res.ok === false ? 'bad' : 'good'), verdict));
    box.appendChild(row);
  }
}

function renderOrder(order) {
  const box = $('order');
  if (!order) {
    box.textContent = 'No order yet.';
    box.classList.add('empty');
    return;
  }
  box.classList.remove('empty');
  box.textContent = '';
  box.appendChild(el('div', null, order.order_id));
  box.appendChild(el('div', 'muted', order.restaurant?.name + ' · Rs ' + order.total));
  box.appendChild(el('div', 'status', order.status));
}

async function start() {
  const allergens = $('allergens').value.split(',').map((s) => s.trim()).filter(Boolean);
  const body = { diet: $('diet').value, allergens, city: $('city').value, budget: Number($('budget').value) || 500 };
  $('start').disabled = true;
  try {
    const res = await fetch('/api/eval/token', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) });
    const data = await res.json();
    state.token = data.token;
    setup.hidden = true;
    log.hidden = false;
    composer.hidden = false;
    chips.hidden = false;
    $('mode-pill').textContent = 'demo profile · ' + data.profile.diet;
    addMessage('agent', 'Hi. I can order for you in ' + data.profile.city + '. Tell me what you want, or tap one of the examples below.');
    for (const s of SAMPLES) {
      const b = el('button', null, s);
      b.type = 'button';
      b.addEventListener('click', () => send(s));
      chips.appendChild(b);
    }
  } catch (err) {
    $('start').disabled = false;
    addMessage('agent', 'Could not start a session just now. Try again in a moment.');
  }
}

async function send(text) {
  const message = (text || $('input').value || '').trim();
  if (!message || state.busy) return;
  state.busy = true;
  $('input').value = '';
  addMessage('user', message);
  const bubble = addMessage('agent', '');
  state.calls = [];
  renderTrace([]);

  try {
    const res = await fetch('/api/chat/stream', {
      method: 'POST',
      headers: { 'content-type': 'application/json', authorization: 'Bearer ' + state.token },
      body: JSON.stringify({ message, session_id: state.session })
    });
    if (!res.body) throw new Error('no stream');
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    let event = null;

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split('\n\n');
      buffer = parts.pop();
      for (const part of parts) {
        const lines = part.split('\n');
        let name = event;
        let payload = '';
        for (const line of lines) {
          if (line.startsWith('event:')) name = line.slice(6).trim();
          if (line.startsWith('data:')) payload += line.slice(5).trim();
        }
        if (!payload) continue;
        let data = null;
        try { data = JSON.parse(payload); } catch { continue; }
        if (name === 'tool') { state.calls.push(data); renderTrace(state.calls); }
        else if (name === 'cart') renderCart(data);
        else if (name === 'token') bubble.textContent += data;
        else if (name === 'done') {
          bubble.innerHTML = fmt(bubble.textContent);
          const cartRes = await fetch('/api/cart', { headers: { authorization: 'Bearer ' + state.token } });
          if (cartRes.ok) renderCart(await cartRes.json());
          const orderRes = await fetch('/api/orders', { headers: { authorization: 'Bearer ' + state.token } });
          if (orderRes.ok) {
            const orders = (await orderRes.json()).orders || [];
            if (orders.length) renderOrder(orders[0]);
          }
        }
      }
    }
  } catch (err) {
    bubble.textContent = 'Something went wrong reaching the agent. Nothing was ordered.';
  }
  log.scrollTop = log.scrollHeight;
  state.busy = false;
}

$('start').addEventListener('click', start);
composer.addEventListener('submit', (e) => { e.preventDefault(); send(); });

fetch('/api/health').then((r) => r.json()).then((d) => {
  $('mode-pill').textContent = d.mcp_tools ? d.mcp_tools.length + ' MCP tools live' : 'ready';
}).catch(() => {});
