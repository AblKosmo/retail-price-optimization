# Dynamic Retail Price Optimization
# Dominick's Finer Foods - Bottled Juices

import time
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
import requests
from scipy import sparse
from scipy.optimize import minimize, Bounds, LinearConstraint, nnls

N = 5
MIN_MARGIN = 0.10
DELTA = 0.05
LAMBDA = 10.0
METHODS = ['SLSQP', 'trust-constr', 'COBYLA']

# 1. Load data

DATA = Path('retail_data')
DATA.mkdir(exist_ok=True)
ROOT = ('https://www.chicagobooth.edu/research/kilts/research-data/'
        '-/media/enterprise/centers/kilts/datasets/dominicks-dataset/')
URLS = {
    'upcbjc.csv': ROOT + 'upc_csv-files/upcbjc.csv',
    'wbjc.zip': ROOT + 'movement_csv-files/wbjc.zip'
}


def find_file(stem):
    for folder in [DATA, Path.cwd()]:
        for path in folder.glob(stem + '*'):
            if path.is_file() and path.suffix.lower() in ['.csv', '.zip']:
                return path
    return None


def download(name, url):
    path = DATA / name
    temp = path.with_suffix(path.suffix + '.part')
    try:
        with requests.get(url, stream=True, timeout=(20, 120),
                          headers={'User-Agent': 'Mozilla/5.0'}) as response:
            response.raise_for_status()
            with temp.open('wb') as file:
                for chunk in response.iter_content(1024 * 1024):
                    file.write(chunk)
        if name.endswith('.zip') and not zipfile.is_zipfile(temp):
            raise ValueError('Expected a ZIP file')
        if name.endswith('.csv'):
            with temp.open('rb') as file:
                if file.read(100).lstrip().startswith(b'<'):
                    raise ValueError('Expected a CSV file')
        temp.replace(path)
        print('Downloaded:', name)
    finally:
        temp.unlink(missing_ok=True)


def get_csv(stem):
    path = find_file(stem)
    if path is None:
        raise FileNotFoundError(stem + ': download the Bottled Juices data first.')
    if path.suffix.lower() == '.csv':
        return path
    with zipfile.ZipFile(path) as archive:
        csv_files = [item for item in archive.infolist()
                     if item.filename.lower().endswith('.csv')
                     and not item.filename.startswith('__MACOSX')]
        if not csv_files:
            raise ValueError(f'No CSV in {path}')
        member = max(csv_files, key=lambda item: item.file_size)
        target = DATA / Path(member.filename).name
        if not target.exists() or target.stat().st_size != member.file_size:
            with archive.open(member) as source, target.open('wb') as output:
                shutil.copyfileobj(source, output)
    return target


for name, url in URLS.items():
    if find_file(Path(name).stem) is None:
        try:
            download(name, url)
        except Exception as error:
            print('Download failed:', error)

if find_file('upcbjc') is None or find_file('wbjc') is None:
    print('Get the Bottled Juices files from:')
    print('https://www.chicagobooth.edu/research/kilts/research-data/dominicks')
    try:
        from google.colab import files
        files.upload()
    except ImportError:
        raise RuntimeError('Place both data files in the working directory.')

upc_path = get_csv('upcbjc')
sales_path = get_csv('wbjc')
print('Using:', upc_path, sales_path)

# 2. Clean data


def normalize(frame):
    frame.columns = frame.columns.str.strip().str.upper()
    return frame


products = normalize(pd.read_csv(upc_path, encoding='latin1', low_memory=False))
assert {'UPC', 'DESCRIP'}.issubset(products.columns)
if 'SIZE' not in products:
    products['SIZE'] = ''
products['UPC'] = pd.to_numeric(products['UPC'], errors='coerce')
products = products.dropna(subset=['UPC']).drop_duplicates('UPC')
products['UPC'] = products['UPC'].astype('int64')
products = products[['UPC', 'DESCRIP', 'SIZE']]

header = pd.read_csv(sales_path, nrows=0, encoding='latin1').columns
columns = {c.strip().upper(): c for c in header}
qty_col = 'QTY' if 'QTY' in columns else 'QU'
required = ['STORE', 'UPC', 'WEEK', 'MOVE', 'PRICE', qty_col, 'PROFIT', 'OK']
assert set(required).issubset(columns), f'Missing columns: {header}'

parts = []
raw_count = 0
chunks = pd.read_csv(sales_path, usecols=[columns[c] for c in required],
                     chunksize=300_000, encoding='latin1', low_memory=False)

for chunk in chunks:
    raw_count += len(chunk)
    chunk = normalize(chunk).rename(columns={qty_col: 'QTY'})
    chunk = chunk.apply(pd.to_numeric, errors='coerce')
    chunk = chunk.replace([np.inf, -np.inf], np.nan).dropna()
    valid = ((chunk.OK == 1) & (chunk.PRICE > 0) & (chunk.QTY > 0)
             & (chunk.MOVE >= 0) & (chunk.PROFIT < 100))
    chunk = chunk[valid].copy()
    chunk['UNIT_PRICE'] = chunk.PRICE / chunk.QTY
    chunk['UNIT_COST'] = chunk.UNIT_PRICE * (1 - chunk.PROFIT / 100)
    chunk = chunk[(chunk.UNIT_COST > 0) & (chunk.UNIT_PRICE > 0)]
    parts.append(chunk[['STORE', 'UPC', 'WEEK', 'MOVE',
                        'UNIT_PRICE', 'UNIT_COST', 'PROFIT']])
    if len(parts) % 10 == 0:
        print(f'Rows read: {raw_count:,}')

assert parts, 'No movement data read'
df = pd.concat(parts, ignore_index=True)
del parts
for column in ['STORE', 'UPC', 'WEEK']:
    df[column] = df[column].astype('int64')
df = df[df.UPC.isin(products.UPC)]
df = df.drop_duplicates(['STORE', 'UPC', 'WEEK'], keep=False)
print(f'Raw rows: {raw_count:,}; cleaned rows: {len(df):,}')

# 3. Select products and split data

size_map = products.set_index('UPC')['SIZE'].fillna('').astype(str).str.strip().str.upper()


def choose_panel(data):
    stores = data.STORE.value_counts().index
    for ntr, nval, ntest in [(104, 26, 12), (78, 20, 12), (52, 13, 12)]:
        length = ntr + nval + ntest
        for store in stores:
            sales = data[data.STORE == store]
            if len(sales) < N * length:
                continue
            counts = sales.UPC.value_counts()
            sales = sales[sales.UPC.isin(counts[counts >= length].index)]
            if sales.UPC.nunique() < N:
                continue

            prices = sales.pivot(index='WEEK', columns='UPC', values='UNIT_PRICE')
            prices = prices.reindex(range(int(prices.index.min()), int(prices.index.max()) + 1))
            complete = prices.notna().rolling(length, min_periods=length).sum().eq(length)
            ends = complete.index[complete.sum(axis=1) >= N][::-1]
            for end in ends:
                weeks = np.arange(end - length + 1, end + 1)
                ids = complete.columns[complete.loc[end]]
                variation = prices.loc[weeks[:ntr], ids].nunique()
                ids = variation[variation >= 4].index
                if len(ids) < N:
                    continue

                train = sales[sales.WEEK.isin(weeks[:ntr]) & sales.UPC.isin(ids)]
                stats = train.groupby('UPC').agg(volume=('MOVE', 'mean'),
                                                  cost=('UNIT_COST', 'median'),
                                                  high=('UNIT_PRICE', 'max'))
                stats = stats[(stats.volume > 0) & (stats.high > stats.cost / (1 - MIN_MARGIN))]
                if len(stats) < N:
                    continue

                # Prefer products with the same package size.
                stats['size'] = size_map.reindex(stats.index).fillna('')
                groups = [g for size, g in stats.groupby('size') if size and len(g) >= N]
                best = max(groups, key=lambda g: g.volume.nlargest(N).sum()) if groups else stats
                ids = best.volume.nlargest(N).index.to_list()
                panel = sales[sales.UPC.isin(ids) & sales.WEEK.isin(weeks)].copy()
                return panel, store, weeks, ids, ntr, nval, ntest
    raise RuntimeError('Could not find five products with enough price history.')


panel, store, weeks, upcs, ntr, nval, T = choose_panel(df)
panel = panel.merge(products, on='UPC', how='left', validate='many_to_one')
panel['GROSS_PROFIT'] = (panel.UNIT_PRICE - panel.UNIT_COST) * panel.MOVE
panel = panel.sort_values(['WEEK', 'UPC'])
assert len(panel) == len(weeks) * N
wtrain = weeks[:ntr]
wval = weeks[ntr:ntr + nval]
wtest = weeks[-T:]
train = panel[panel.WEEK.isin(wtrain)].copy()
validation = panel[panel.WEEK.isin(wval)].copy()
test = panel[panel.WEEK.isin(wtest)].copy()
print(f'Store: {store} | Weeks: {weeks[0]}-{weeks[-1]} | Split: {ntr}/{nval}/{T}')

# 4. Demand model


def matrix(frame, column):
    table = frame.pivot(index='WEEK', columns='UPC', values=column)
    return table.reindex(columns=upcs).sort_index().to_numpy(float)


P_train, Q_train = matrix(train, 'UNIT_PRICE'), matrix(train, 'MOVE')
P_val, Q_val = matrix(validation, 'UNIT_PRICE'), matrix(validation, 'MOVE')
P_test, Q_test = matrix(test, 'UNIT_PRICE'), matrix(test, 'MOVE')


def seasonal(weeks):
    angle = 2 * np.pi * np.asarray(weeks) / 52
    return np.column_stack([np.ones(len(angle)), np.sin(angle), np.cos(angle)])


def fit_model(cross_prices=True):
    coefficients = np.zeros((N, 3))
    elasticities = np.zeros((N, N))
    for i in range(N):
        columns = list(range(N)) if cross_prices else [i]
        X = np.column_stack([seasonal(wtrain), np.log(P_train[:, columns])])
        model = sm.GLM(Q_train[:, i], X, family=sm.families.Poisson())
        result = model.fit(maxiter=200)
        if not result.converged:
            print(f'Warning: demand model did not converge for P{i + 1}')
        coefficients[i] = result.params[:3]
        elasticities[i, columns] = result.params[3:]
    return coefficients, elasticities


def predict(prices, weeks, coefficients, elasticities):
    log_demand = seasonal(weeks) @ coefficients.T
    log_demand += np.log(prices) @ elasticities.T
    return np.exp(log_demand)


own_coef, own_E = fit_model(False)
coef, E = fit_model(True)
if np.any(np.diag(E) >= 0):
    print('Warning: some own-price elasticities are nonnegative.')

rows = []
for name, coefficients, elasticities in [('Own-price only', own_coef, own_E),
                                         ('Cross-price', coef, E)]:
    for split, prices, sales, period in [('Training', P_train, Q_train, wtrain),
                                        ('Validation', P_val, Q_val, wval),
                                        ('Test', P_test, Q_test, wtest)]:
        error = sales - predict(prices, period, coefficients, elasticities)
        total_variation = np.sum((sales - sales.mean(axis=0)) ** 2)
        rows.append({'Model': name, 'Split': split,
                     'RMSE': np.sqrt(np.mean(error ** 2)),
                     'MAE': np.mean(np.abs(error)),
                     'R2': 1 - np.sum(error ** 2) / total_variation if total_variation else np.nan})
model_metrics = pd.DataFrame(rows)

# 5. Price optimization

cost = np.median(matrix(train, 'UNIT_COST'), axis=0)
reference_prices = np.median(P_train, axis=0)


def make_problem(delta=DELTA):
    lower = np.maximum(P_train.min(axis=0), cost / (1 - MIN_MARGIN))
    upper = P_train.max(axis=0)
    if np.any(lower > upper):
        raise ValueError('Infeasible price bounds')
    start = np.tile(np.clip(reference_prices, lower, upper), T)

    # Weekly price changes must satisfy C @ x <= 0.
    rows = []
    for week in range(1, T):
        for i in range(N):
            previous = (week - 1) * N + i
            current = week * N + i
            increase = np.zeros(N * T)
            decrease = np.zeros(N * T)
            increase[previous], increase[current] = -(1 + delta), 1
            decrease[previous], decrease[current] = 1 - delta, -1
            rows.extend([increase, decrease])

    return {
        'n': N, 't': T, 'E': E,
        'A': np.exp(seasonal(wtest) @ coef.T), 'cost': cost,
        'lambda': LAMBDA, 'lower': np.tile(lower, T),
        'upper': np.tile(upper, T), 'start': start, 'C': np.array(rows)
    }


def demand(x, model):
    prices = np.asarray(x).reshape(model['t'], model['n'])
    positive_prices = np.maximum(prices, 1e-12)
    return model['A'] * np.exp(np.log(positive_prices) @ model['E'].T)


def gross_profit(x, model):
    prices = np.asarray(x).reshape(model['t'], model['n'])
    return np.sum((prices - model['cost']) * demand(x, model))


def penalty(x, model):
    prices = np.asarray(x).reshape(model['t'], model['n'])
    return model['lambda'] * np.sum(np.diff(prices, axis=0) ** 2)


def objective(x, model):
    return -gross_profit(x, model) + penalty(x, model)


def gradient(x, model):
    prices = np.asarray(x).reshape(model['t'], model['n'])
    sales = demand(x, model)
    grad_profit = sales + ((prices - model['cost']) * sales) @ model['E'] / prices
    grad = -grad_profit
    change = 2 * model['lambda'] * np.diff(prices, axis=0)
    grad[1:] += change
    grad[:-1] -= change
    return grad.ravel()


def hessian(x, model):
    n, t = model['n'], model['t']
    prices = np.asarray(x).reshape(t, n)
    sales = demand(x, model)
    e = model['E']
    H = np.zeros((n * t, n * t))

    # Profit derivatives within each week.
    for week in range(t):
        p = prices[week]
        d = sales[week]
        for k in range(n):
            for j in range(n):
                value = d[k] * e[k, j] / p[j] + d[j] * e[j, k] / p[k]
                for i in range(n):
                    second = e[i, k] * e[i, j]
                    if k == j:
                        second -= e[i, k]
                    second *= d[i] / (p[k] * p[j])
                    value += (p[i] - model['cost'][i]) * second
                H[week * n + k, week * n + j] = -value

    # Price-change penalty between consecutive weeks.
    for week in range(1, t):
        for i in range(n):
            a, b = (week - 1) * n + i, week * n + i
            weight = 2 * model['lambda']
            H[a, a] += weight
            H[b, b] += weight
            H[a, b] -= weight
            H[b, a] -= weight
    return H


# 6. Numerical checks

problem = make_problem()
x = problem['start']
print('Decision variables:', len(x))
rng = np.random.default_rng(5403)
v = rng.normal(size=len(x))
v /= np.linalg.norm(v)
h = 1e-5
fd = (objective(x + h * v, problem) - objective(x - h * v, problem)) / (2 * h)
fd_h = (gradient(x + h * v, problem) - gradient(x - h * v, problem)) / (2 * h)
print('Gradient directional error:', abs(fd - gradient(x, problem) @ v))
print('Hessian directional error:', np.max(np.abs(fd_h - hessian(x, problem) @ v)))
print('Smallest starting Hessian eigenvalue:', np.linalg.eigvalsh(hessian(x, problem)).min())


def inequalities(x, model):
    return np.concatenate([model['lower'] - x, x - model['upper'], model['C'] @ x])


def violation(x, model):
    return max(0.0, float(np.max(inequalities(x, model))))


def kkt_residuals(x, model, scale):
    identity = np.eye(len(x))
    constraint_gradients = np.vstack([-identity, identity, model['C']])
    g = inequalities(x, model)
    active = g >= -1e-4
    grad = gradient(x, model) / scale
    multipliers = np.zeros(len(g))
    if active.any():
        try:
            multipliers[active] = nnls(constraint_gradients[active].T, -grad)[0]
        except RuntimeError:
            return np.nan, np.nan
    stationarity = np.max(np.abs(grad + constraint_gradients.T @ multipliers))
    complementarity = np.max(np.abs(multipliers * g))
    return stationarity, complementarity


# 7. Compare optimization methods


def solve(model, method):
    start = model['start'].copy()
    scale = max(1.0, abs(gross_profit(start, model)))

    def fun(x):
        return objective(x, model) / scale

    def jac(x):
        return gradient(x, model) / scale

    def hess(x):
        return sparse.csr_matrix(hessian(x, model) / scale)

    bounds = Bounds(model['lower'], model['upper'])
    linear = LinearConstraint(model['C'], -np.inf, 0)
    before = time.perf_counter()

    if method == 'SLSQP':
        result = minimize(fun, start, method=method, jac=jac, bounds=bounds,
                          constraints=[linear],
                          options={'maxiter': 500, 'ftol': 1e-10})
    elif method == 'trust-constr':
        result = minimize(fun, start, method=method, jac=jac, hess=hess, bounds=bounds,
                          constraints=[linear],
                          options={'maxiter': 500, 'gtol': 1e-8, 'sparse_jacobian': True})
    else:
        constraints = {'type': 'ineq', 'fun': lambda x: -inequalities(x, model)}
        result = minimize(fun, start, method=method, constraints=[constraints],
                          options={'maxiter': 5000, 'rhobeg': 0.1, 'tol': 1e-7, 'catol': 1e-6})

    seconds = time.perf_counter() - before
    stationarity, complementarity = kkt_residuals(result.x, model, scale)
    row = {
        'Method': method, 'Gross_profit': gross_profit(result.x, model),
        'Penalty': penalty(result.x, model), 'Net_objective': -objective(result.x, model),
        'Seconds': seconds, 'Iterations': getattr(result, 'nit', np.nan),
        'Evaluations': result.nfev, 'Max_violation': violation(result.x, model),
        'KKT_stationarity_scaled': stationarity, 'KKT_complementarity_scaled': complementarity,
        'Success': bool(result.success), 'Message': str(result.message)
    }
    return result, row


# Benchmark: optimal price = 4.
for method in METHODS:
    check = minimize(lambda x: -(x[0] - 2) * 1000 / x[0] ** 2,
                     [3.0], method=method, bounds=[(2.5, 6.0)])
    print(method, 'benchmark price:', round(check.x[0], 4))

solutions = {}
rows = []
for method in METHODS:
    print('Running', method, flush=True)
    result, row = solve(problem, method)
    solutions[method] = result
    rows.append(row)
    print(method, result.message)
solver_results = pd.DataFrame(rows)

# 8. Profit comparison

feasible = solver_results[solver_results.Success & (solver_results.Max_violation <= 1e-5)]
strategies = {'Historical': P_test.ravel(), 'Fixed': problem['start']}
if not feasible.empty:
    best_method = feasible.loc[feasible.Net_objective.idxmax(), 'Method']
    strategies['Optimized'] = solutions[best_method].x
    print('Selected solver:', best_method)
else:
    print('No successful feasible solver.')

profits = [gross_profit(prices, problem) for prices in strategies.values()]
print('Observed historical gross profit:', round(test.GROSS_PROFIT.sum(), 2))

plt.figure(figsize=(6, 3.5))
plt.bar(list(strategies), profits)
plt.ylabel('Projected gross profit ($)')
plt.tight_layout()

# 9. Sensitivity analysis

limits = [0.02, 0.05, 0.10, 0.20]
rows = []
for limit in limits:
    scenario = make_problem(delta=limit)
    result, row = solve(scenario, 'SLSQP')
    rows.append({'Weekly_limit_pct': 100 * limit, **row})
sensitivity = pd.DataFrame(rows)
valid = sensitivity[sensitivity.Success & (sensitivity.Max_violation <= 1e-5)]

plt.figure(figsize=(6, 3.5))
plt.plot(valid.Weekly_limit_pct, valid.Gross_profit, 'o-')
plt.xticks([2, 5, 10, 20])
plt.xlabel('Maximum weekly price change (%)')
plt.ylabel('Projected gross profit ($)')
if valid.empty:
    plt.title('No successful feasible scenarios')
plt.tight_layout()
plt.show()
