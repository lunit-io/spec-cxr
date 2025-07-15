import os
import json

# Use an environment variable to allow overriding the categories directory.
_BASE_DIR = os.environ.get("CATEGORIES_DIR", os.path.join('configs', 'categories'))
FINDING_PATH = os.path.join(_BASE_DIR, 'finding_category.txt')
DDX_PATH = os.path.join(_BASE_DIR, 'ddx_category.txt')

def finding_category_text():
    with open(FINDING_PATH, 'r') as file:
        finding_category = file.read()
    return finding_category

def ddx_category_text():
    with open(DDX_PATH, 'r') as file:
        ddx_category = file.read()
    return ddx_category

def _make_category_list(category_path):
    with open(category_path, 'r') as file:
        category = file.read().replace('\n', '').replace("'", '"')
    category_json = json.loads(category)
    category_list = []
    for category, subcategories in category_json.items():
        for subcategory in subcategories:
            category_list.append(subcategory['Subcategory'])
    return category_list

def finding_category_list():
    return _make_category_list(FINDING_PATH)

def ddx_category_list():
    return _make_category_list(DDX_PATH)
