"""Stage order and supported Warehouse partner combinations."""
import itertools

WAREHOUSE = 1
PARTNERS = (0, 2, 3)
NEIGHBORS = (0, 2)
COMBINATIONS = tuple(''.join(policy) for policy in itertools.product('BS', repeat=3))
POLICY = {'B': 'bs', 'S': 'Strm'}
STAGES = ('retailer', 'warehouse', 'distributor', 'manufacturer')
