Here's how you can add a new rule to enforce **SQL identifier length limits** (e.g., disallowing identifiers longer than 8 characters):

---

### **1. Create a new rule file**
Create a new file in `src/sqlfluff/rules/aliasing/` named `AL11.py` (following the existing naming convention):

```python
"""Implementation of Rule AL11: Enforce identifier length limits."""

from typing import Optional

from sqlfluff.core.rules import BaseRule, LintResult, RuleContext
from sqlfluff.core.rules.crawlers import SegmentSeekerCrawler
from sqlfluff.utils.functional import FunctionalContext

class Rule_AL11(BaseRule):
    """Enforce identifier lengths in SQL statements.

    **Anti-pattern**
    Long identifiers like `customers_customers_customers` are discouraged.

    .. code-block:: sql

        SELECT
            customers_customers_customers.first_name
        FROM customers_customers_customers;

    **Best practice**
    Use shorter identifiers (e.g., `customers`).
    """

    name = "identifier.length"
    aliases = ("L011",)
    groups = ("all", "core", "identifier")
    config_keywords = ["max_identifier_length"]
    crawl_behaviour = SegmentSeekerCrawler({"select_statement", "insert_statement", "update_statement", "delete_statement"})

    def _eval(self, context: RuleContext) -> Optional[list[LintResult]]:
        """Identify identifiers in SQL statements and check their lengths."""
        self.max_identifier_length: Optional[int]

        assert context.segment.is_type("select_statement") or \
               context.segment.is_type("insert_statement") or \
               context.segment.is_type("update_statement") or \
               context.segment.is_type("delete_statement")

        children = FunctionalContext(context).segment.children()
        identifiers = children.recursive_crawl("identifier")

        return self._lint_identifiers(identifiers) or None

    def _lint_identifiers(self, identifiers) -> Optional[list[LintResult]]:
        """Lint all identifiers for length violations."""
        violation_buff = []

        for identifier in identifiers:
            if self.max_identifier_length is not None and len(identifier.raw) > self.max_identifier_length:
                violation_buff.append(
                    LintResult(
                        anchor=identifier,
                        description=(
                            "Identifiers should not exceed {} characters."
                        ).format(self.max_identifier_length),
                    )
                )

        return violation_buff or None
```

---

### **2. Register the rule in `__init__.py`**
Add `Rule_AL11` to the `get_rules()` list in `src/sqlfluff/rules/aliasing/__init__.py`:

```python
from sqlfluff.rules.aliasing.AL11 import Rule_AL11

return [
    Rule_AL01,
    Rule_AL02,
    Rule_AL03,
    Rule_AL04,
    Rule_AL05,
    Rule_AL06,
    Rule_AL07,
    Rule_AL08,
    Rule_AL09,
    Rule_AL10,
    Rule_AL11,  # <-- Add this line
]
```

---

### **3. Add the config option**
Update `src/sqlfluff/core/default_config.cfg` to include the new rule:

```ini
[sqlfluff:rules:identifier.length]
max_identifier_length = 8
```

---

### **4. Add a test case**
Create a new test file in `test/fixtures/rules/std_rule_cases/AL11.yml`:

```yaml
rule: AL11

test_pass_no_config:
  pass_str: |
    SELECT
      id,  -- Short identifier (passes)
      first_name,  -- Short identifier (passes)
    FROM users;

test_fail_identifier_too_long:
  fail_str: |
    SELECT
      customers_customers_customers.first_name,  -- Too long (fails)
      customers_customers_customers.id
    FROM customers_customers_customers;
  configs:
    rules:
      identifier.length:
        max_identifier_length: 8

test_pass_with_config:
  pass_str: |
    SELECT
      customers_customers.first_name,  -- <=8 chars (passes)
      customers_customers.id
    FROM customers_customers;
  configs:
    rules:
      identifier.length:
        max_identifier_length: 10  # Allow longer than 8 chars
```

---

### **5. Update the plugin bundle config**
Ensure the rule is properly registered in `sqlfluff.rules.aliasing.__init__.py` by adding it to `get_configs_info()`:

```python
"max_identifier_length": {
    "validation": range(1000),
    "definition": (
        "The maximum length of identifiers to allow without raising a violation."
    ),
}
```

---

### **How to Use the Rule**
1. Run SQLFluff with the new rule:
   ```bash
   sqlfluff lint --rules identifier.length your_sql_file.sql
   ```
2. Configure it in `sqlfluff.cfg` or `pyproject.toml`:
   ```ini
   [sqlfluff:rules]
   identifier.length = True
   ```

This rule will now enforce that SQL identifiers (table/column names, aliases) are **≤8 characters long** by default. Adjust `max_identifier_length` in the config to your preference.