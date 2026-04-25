// SmartCart AI — Frontend JavaScript

const API = ''; // Flask runs on same origin
let allProducts = [];
let cart = [];
let activeCategory = 'All';

const PRODUCT_ICONS = {
  "Milk":"🥛","Bread":"🍞","Eggs":"🥚","Butter":"🧈","Cheese":"🧀",
  "Apple":"🍎","Banana":"🍌","Orange":"🍊","Grapes":"🍇","Mango":"🥭",
  "Chicken":"🍗","Fish":"🐟","Rice":"🍚","Pasta":"🍝","Noodles":"🍜",
  "Shampoo":"🧴","Soap":"🧼","Toothpaste":"🦷","Detergent":"🧹","Tissue":"🧻",
  "Coffee":"☕","Tea":"🍵","Sugar":"🍬","Salt":"🧂","Oil":"🫙"
};

const ACTION_ICONS = {
  "No Action": "✅",
  "Recommend Item": "💡",
  "Give Discount": "🏷️"
};

const ACTION_COLORS = {
  "No Action": "var(--green)",
  "Recommend Item": "var(--blue)",
  "Give Discount": "var(--orange)"
};

// ── Init ──────────────────────────────────────────────────────────────
async function init() {
  const res = await fetch('/products');
  const data = await res.json();
  allProducts = data.products;
  renderCategoryFilters();
  renderProducts(allProducts);
}

// ── Product Rendering ────────────────────────────────────────────────
function renderCategoryFilters() {
  const cats = ['All', ...new Set(allProducts.map(p => p.category))];
  const el = document.getElementById('categoryFilters');
  el.innerHTML = cats.map(c =>
    `<div class="cat-pill ${c === 'All' ? 'active' : ''}" onclick="filterByCategory('${c}')">${c}</div>`
  ).join('');
}

function filterByCategory(cat) {
  activeCategory = cat;
  document.querySelectorAll('.cat-pill').forEach(p => {
    p.classList.toggle('active', p.textContent === cat);
  });
  const query = document.getElementById('searchInput').value.toLowerCase();
  applyFilters(query, cat);
}

function filterProducts() {
  const query = document.getElementById('searchInput').value.toLowerCase();
  applyFilters(query, activeCategory);
}

function applyFilters(query, category) {
  const filtered = allProducts.filter(p => {
    const matchCat = category === 'All' || p.category === category;
    const matchQ = p.name.toLowerCase().includes(query);
    return matchCat && matchQ;
  });
  renderProducts(filtered);
}

function renderProducts(products) {
  const grid = document.getElementById('productsGrid');
  grid.innerHTML = products.map(p => {
    const selected = cart.some(c => c.name === p.name);
    return `
      <div class="product-card ${selected ? 'selected' : ''}" onclick="toggleCart('${p.name}')" id="pc-${p.name}">
        <span class="product-icon">${p.icon || PRODUCT_ICONS[p.name] || '🛍️'}</span>
        <span class="product-name">${p.name}</span>
        <span class="product-price">₹${p.price}</span>
        <span class="product-cat">${p.category}</span>
      </div>`;
  }).join('');
}

// ── Cart Management ──────────────────────────────────────────────────
function toggleCart(name) {
  const product = allProducts.find(p => p.name === name);
  if (!product) return;

  const idx = cart.findIndex(c => c.name === name);
  if (idx >= 0) {
    cart.splice(idx, 1);
  } else {
    cart.push(product);
  }

  updateCartUI();
  // Refresh product card selected state
  const card = document.getElementById(`pc-${name}`);
  if (card) card.classList.toggle('selected', cart.some(c => c.name === name));
}

function removeFromCart(name) {
  cart = cart.filter(c => c.name !== name);
  updateCartUI();
  // Deselect product card
  const card = document.getElementById(`pc-${name}`);
  if (card) card.classList.remove('selected');
}

function clearCart() {
  cart = [];
  updateCartUI();
  document.querySelectorAll('.product-card').forEach(c => c.classList.remove('selected'));
  hideResults();
  showToast('Cart cleared');
}

function updateCartUI() {
  const listEl = document.getElementById('cartList');
  const countEl = document.getElementById('cartCount');
  const totalEl = document.getElementById('cartTotal');

  const total = cart.reduce((s, p) => s + p.price, 0);

  countEl.textContent = `${cart.length} item${cart.length !== 1 ? 's' : ''}`;
  totalEl.textContent = `₹${total}`;

  if (cart.length === 0) {
    listEl.innerHTML = `<div class="cart-empty"><span>🛒</span><p>Add items from the catalog</p></div>`;
    return;
  }

  listEl.innerHTML = cart.map(p => `
    <div class="cart-item">
      <span class="cart-item-icon">${p.icon || PRODUCT_ICONS[p.name] || '🛍️'}</span>
      <span class="cart-item-name">${p.name}</span>
      <span class="cart-item-price">₹${p.price}</span>
      <span class="cart-item-remove" onclick="removeFromCart('${p.name}')">✕</span>
    </div>`).join('');
}

// ── API Calls ────────────────────────────────────────────────────────
function cartNames() { return cart.map(p => p.name); }

async function getRecommendations() {
  if (cart.length === 0) { showToast('Please add items to cart first'); return; }
  showLoader();
  try {
    const res = await fetch('/recommend', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ cart: cartNames() })
    });
    const data = await res.json();
    if (data.error) { showToast('Error: ' + data.error); hideLoader(); return; }
    renderRecommendations(data);
  } catch(e) {
    showToast('Network error');
  }
  hideLoader();
}

async function getPredictions() {
  if (cart.length === 0) { showToast('Please add items to cart first'); return; }
  showLoader();
  try {
    const age = parseInt(document.getElementById('userAge').value) || 30;
    const income = parseInt(document.getElementById('userIncome').value) || 50000;
    const res = await fetch('/predict', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ cart: cartNames(), age, income })
    });
    const data = await res.json();
    if (data.error) { showToast('Error: ' + data.error); hideLoader(); return; }
    renderPredictions(data);
  } catch(e) {
    showToast('Network error');
  }
  hideLoader();
}

async function getBestAction() {
  if (cart.length === 0) { showToast('Please add items to cart first'); return; }
  showLoader();
  try {
    const res = await fetch('/action', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ cart: cartNames() })
    });
    const data = await res.json();
    if (data.error) { showToast('Error: ' + data.error); hideLoader(); return; }
    renderAction(data);
  } catch(e) {
    showToast('Network error');
  }
  hideLoader();
}

// ── Render Results ───────────────────────────────────────────────────
function renderRecommendations(data) {
  document.getElementById('resultsEmpty').style.display = 'none';
  const card = document.getElementById('recCard');
  const list = document.getElementById('recList');

  if (!data.recommendations || data.recommendations.length === 0) {
    list.innerHTML = '<p style="color:var(--text3);font-size:13px;">No strong associations found for this cart. Try adding more items.</p>';
  } else {
    list.innerHTML = data.recommendations.map(r => `
      <div class="rec-item">
        <span class="rec-item-icon">${PRODUCT_ICONS[r.item] || '🛍️'}</span>
        <div class="rec-item-info">
          <div class="rec-item-name">${r.item}</div>
          <div class="rec-item-stats">
            <span class="rec-stat">Confidence: <span>${(r.confidence*100).toFixed(1)}%</span></span>
            <span class="rec-stat">Support: <span>${(r.support*100).toFixed(1)}%</span></span>
          </div>
        </div>
        <span class="rec-lift">↑ ${r.lift}×</span>
      </div>`).join('');
  }
  card.style.display = 'block';
}

function renderPredictions(data) {
  document.getElementById('resultsEmpty').style.display = 'none';
  const card = document.getElementById('predCard');
  const metrics = document.getElementById('metricsGrid');
  const modelRes = document.getElementById('modelResults');

  const prob = data.purchase_probability_pct;
  const probColor = prob >= 60 ? 'var(--green)' : prob >= 40 ? 'var(--yellow)' : 'var(--red)';

  const segColors = {
    "Budget Shopper": "var(--blue)",
    "Occasional Buyer": "var(--yellow)",
    "Regular Customer": "var(--green)",
    "Premium Shopper": "var(--orange)"
  };
  const segColor = segColors[data.customer_segment] || 'var(--accent2)';

  metrics.innerHTML = `
    <div class="metric-box">
      <div class="metric-value" style="color:${probColor}">${prob}%</div>
      <div class="metric-label">PURCHASE PROBABILITY</div>
      <div class="prob-bar"><div class="prob-fill" style="width:${prob}%;background:${probColor}"></div></div>
    </div>
    <div class="metric-box">
      <div class="metric-value" style="color:var(--yellow)">₹${data.predicted_cart_value}</div>
      <div class="metric-label">PREDICTED CART VALUE</div>
      <div style="margin-top:6px;font-family:var(--font-mono);font-size:10px;color:var(--text3)">
        Actual: ₹${data.actual_cart_value}
      </div>
    </div>
    <div class="metric-box" style="grid-column:span 2">
      <div class="metric-value" style="color:${segColor};font-size:18px">${data.customer_segment}</div>
      <div class="metric-label">CUSTOMER SEGMENT (K-Means)</div>
    </div>`;

  // Model accuracy table
  const acc = data.model_accuracies || {};
  const rows = Object.entries(acc).map(([model, metrics]) => {
    const val = metrics.Accuracy !== undefined
      ? `Acc: ${(metrics.Accuracy * 100).toFixed(1)}%`
      : `RMSE: ${metrics.RMSE} | R²: ${metrics.R2}`;
    return `<div class="model-row"><span class="model-name">${model}</span><span class="model-metric">${val}</span></div>`;
  }).join('');

  modelRes.innerHTML = rows
    ? `<div style="font-family:var(--font-mono);font-size:10px;color:var(--text3);letter-spacing:1px;margin-bottom:6px">MODEL ACCURACIES</div>${rows}`
    : '';

  card.style.display = 'block';
}

function renderAction(data) {
  document.getElementById('resultsEmpty').style.display = 'none';
  const card = document.getElementById('actionCard');
  const result = document.getElementById('actionResult');
  const qVals = document.getElementById('qValues');

  const color = ACTION_COLORS[data.action] || 'var(--accent2)';
  const icon  = ACTION_ICONS[data.action] || '⚡';

  result.innerHTML = `
    <div class="action-box">
      <span class="action-icon">${icon}</span>
      <div>
        <div class="action-label" style="color:${color}">${data.action}</div>
        <div class="action-msg">${data.message}</div>
        <div style="font-family:var(--font-mono);font-size:10px;color:var(--text3);margin-top:6px">
          Cart State: ${data.state} · Value: ₹${data.cart_value}
        </div>
      </div>
    </div>`;

  // Q-value bars
  const qEntries = Object.entries(data.q_values);
  const maxQ = Math.max(...qEntries.map(([,v]) => Math.abs(v))) || 1;
  qVals.innerHTML = `
    <div style="font-family:var(--font-mono);font-size:10px;color:var(--text3);letter-spacing:1px;margin-bottom:8px">Q-VALUES PER ACTION</div>
    ${qEntries.map(([action, val]) => {
      const pct = Math.min(100, (Math.abs(val) / maxQ) * 100);
      const c = ACTION_COLORS[action] || 'var(--accent2)';
      const isBest = action === data.action;
      return `
        <div class="q-row">
          <span class="q-action-name" style="${isBest ? 'color:'+c : ''}">${isBest ? '▶ ' : '  '}${action}</span>
          <div class="q-bar-wrap"><div class="q-bar" style="width:${pct}%;background:${c}"></div></div>
          <span class="q-val">${val.toFixed(2)}</span>
        </div>`;
    }).join('')}`;

  card.style.display = 'block';
}

// ── Utilities ────────────────────────────────────────────────────────
function showLoader() {
  document.getElementById('loader').style.display = 'flex';
  document.getElementById('resultsEmpty').style.display = 'none';
}
function hideLoader() {
  document.getElementById('loader').style.display = 'none';
}
function hideResults() {
  ['recCard','predCard','actionCard'].forEach(id => {
    document.getElementById(id).style.display = 'none';
  });
  document.getElementById('resultsEmpty').style.display = 'flex';
}
function showToast(msg) {
  const t = document.getElementById('toast');
  t.textContent = msg;
  t.classList.add('show');
  setTimeout(() => t.classList.remove('show'), 2500);
}

// ── Boot ─────────────────────────────────────────────────────────────
init();
