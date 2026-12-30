"""Build the tiny practice database `toy_shop.db` (used by the tests and the demo).

Tables:
    customers(customer_id, name, city, signup_date)
    orders(order_id, customer_id, order_date, amount)
    products(product_id, name, category, price)
    order_items(order_id, product_id, quantity)
"""
import sqlite3                      # [library] Python's built-in SQLite driver
from pathlib import Path            # [library] safe file paths on Windows and Linux

CUSTOMERS = [                       # (customer_id, name, city, signup_date)
    (1, "Asha", "Delhi", "2025-11-02"),
    (2, "Ravi", "Mumbai", "2025-12-15"),
    (3, "Neha", "Delhi", "2025-10-20"),
    (4, "Karan", "Pune", "2026-01-30"),
    (5, "Meera", "Mumbai", "2026-02-14"),   # Meera never ordered -> shows up in LEFT JOIN traps
]

ORDERS = [                          # (order_id, customer_id, order_date, amount)
    (101, 1, "2026-01-05", 500),
    (102, 2, "2026-02-11", 1200),
    (103, 1, "2026-03-20", 300),
    (104, 3, "2025-12-30", 900),
    (105, 4, "2026-04-02", 450),
    (106, 3, "2026-05-15", 700),
    (107, 2, "2026-05-20", None),   # amount unknown (NULL) -> NULL traps in COUNT/AVG
]

PRODUCTS = [                        # (product_id, name, category, price)
    (1, "Notebook", "Stationery", 50),
    (2, "Pen set", "Stationery", 120),
    (3, "Headphones", "Electronics", 1500),
    (4, "USB cable", "Electronics", 250),
]

ORDER_ITEMS = [                     # (order_id, product_id, quantity)
    (101, 1, 4), (101, 4, 1),
    (102, 3, 1),
    (103, 2, 2), (103, 1, 1),
    (104, 3, 1),
    (105, 4, 1), (105, 1, 4),
    (106, 2, 5), (106, 1, 2),
]


def build_toy_shop(db_path="data/toy_shop.db"):
    """Create (or re-create) the toy database and return its path."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()            # start fresh every time, so results never drift
    connection = sqlite3.connect(db_path)
    connection.executescript(
        """
        CREATE TABLE customers (customer_id INTEGER PRIMARY KEY, name TEXT, city TEXT, signup_date TEXT);
        CREATE TABLE orders (order_id INTEGER PRIMARY KEY,
                             customer_id INTEGER REFERENCES customers(customer_id),
                             order_date TEXT, amount REAL);
        CREATE TABLE products (product_id INTEGER PRIMARY KEY, name TEXT, category TEXT, price REAL);
        CREATE TABLE order_items (order_id INTEGER REFERENCES orders(order_id),
                                  product_id INTEGER REFERENCES products(product_id),
                                  quantity INTEGER);
        """
    )
    connection.executemany("INSERT INTO customers VALUES (?, ?, ?, ?)", CUSTOMERS)
    connection.executemany("INSERT INTO orders VALUES (?, ?, ?, ?)", ORDERS)
    connection.executemany("INSERT INTO products VALUES (?, ?, ?, ?)", PRODUCTS)
    connection.executemany("INSERT INTO order_items VALUES (?, ?, ?)", ORDER_ITEMS)
    connection.commit()
    connection.close()
    return str(db_path)


if __name__ == "__main__":
    print("built", build_toy_shop())
