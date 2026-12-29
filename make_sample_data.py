"""Generate a small synthetic dataset so the pipeline can be tested end to end.

For the real project, replace data/urls.csv with the Kaggle 'Phishing Site URLs'
dataset (columns: URL, Label with values good/bad).
"""
import os
import random

import pandas as pd

random.seed(42)
good_domains = ["google.com", "wikipedia.org", "github.com", "amazon.in", "youtube.com",
                "stackoverflow.com", "linkedin.com", "microsoft.com", "nptel.ac.in", "bbc.com"]
good_paths = ["", "about", "docs/index.html", "search?q=python", "products/item/123",
              "blog/2024/post", "courses/ai", "news/world"]
bad_words = ["login", "verify", "secure", "update", "account", "confirm", "bank", "paypal"]
bad_tlds = ["tk", "ml", "xyz", "top", "click", "ga"]
brands = ["paypal", "sbi", "amazon", "google", "netflix", "microsoft", "hdfc"]


def good():
    sub = random.choice(["www", "en", "docs", "m", "blog"])
    tail = random.choice(["", f"?id={random.randint(1, 99999)}", f"/page{random.randint(1, 500)}"])
    return f"https://{sub}.{random.choice(good_domains)}/{random.choice(good_paths)}{tail}"


def bad():
    kind = random.randint(0, 3)
    w = random.choice(bad_words)
    b = random.choice(brands)
    if kind == 0:
        ip = ".".join(str(random.randint(1, 254)) for _ in range(4))
        return f"http://{ip}/{w}/{b}/index.php?id={random.randint(1000, 99999)}"
    if kind == 1:
        return f"http://{b}-{w}.{random.choice(bad_tlds)}/{w}/{random.randint(1, 999)}.html"
    if kind == 2:
        return f"http://{b}.{w}.secure-{random.randint(10, 99)}.com/@{w}/signin?user={random.randint(1, 9999)}"
    return f"http://bit.ly/{''.join(random.choices('abcdefgh0123456789', k=7))}"


rows = [(good(), "good") for _ in range(1500)] + [(bad(), "bad") for _ in range(1500)]
random.shuffle(rows)
os.makedirs("data", exist_ok=True)
pd.DataFrame(rows, columns=["URL", "Label"]).to_csv("data/urls.csv", index=False)
print("Wrote data/urls.csv (synthetic sample, 3000 rows)")
