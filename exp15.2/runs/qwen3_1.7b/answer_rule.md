To add a new rule to the project that reports identifiers (like table names, column names, aliases, and functions) longer than 8 characters, follow these steps:

### 1. **Create the New Rule File**
Create a new Python file in the `src/sqlfluff/rules/aliasing/` directory. For example, create `AL11.py`.

### 2. **Implement the Rule**
Here's the implementation of `Rule_AL11`:

```python
from sqlfluff.core.rules import BaseRule
from sqlfluff.core.rules.crawlers import SegmentSeekerCrawler
from sqlfluff.utils.functional import FunctionalContext

class Rule_AL11(BaseRule):
    name = "aliasing.length"
    aliases = ("L077",)
    groups = ("all", "core", "aliasing")
    config_keywords = ["max_alias_length"]
    crawl_behaviour = SegmentSeekerCrawler({"select_statement"})

    def _eval(self, context: RuleContext) -> Optional[list[LintResult]]:
        self.max_alias_length: Optional[int]

        assert context.segment.is_type("select_statement")
        children = FunctionalContext(context).segment.children()
        from_expression_elements = children.recursive_crawl("from_expression_element")

        return self._lint_aliases(from_expression_elements) or None

    def _lint_aliases(self, from_expression_elements) -> Optional[list[LintResult]]:
        violation_buff = []

        for from_expression_element in from_expression_elements:
            table_expression = from_expression_element.get_child("table_expression")
            table_ref = (
                table_expression.get_child("object_reference")
                if table_expression
                else None
            )

            if not table_ref:
                continue

            alias_exp_ref = from_expression_element.get_child("alias_expression")
            if alias_exp_ref is None:
                continue

            alias_identifier_ref = alias_exp_ref.get_child("identifier")

            if self.max_alias_length is not None:
                if len(alias_identifier_ref.raw) > self.max_alias_length:
                    violation_buff.append(
                        LintResult(
                            anchor=alias_identifier_ref,
                            description=(
                                "Identifiers should be no more than {} character(s) long."
                            ).format(self.max_alias_length),
                        )
                    )

        return violation_buff or None
```

### 3. **Register the Rule**
Register the new rule in the `get_rules` function of `__init__.py`:

```python
from sqlfluff.rules.aliasing.AL11 import Rule_AL11

# Add the new rule to the list of rules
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
    Rule_AL11,
]
```

### 4. **Update Configuration**
Add the rule to the configuration to enforce the maximum length of 8 characters:

```yaml
[sqlfluff:rules:aliasing.length]
max_alias_length = 8
```

### 5. **Create a Test Case**
Create a test case in `test/fixtures/rules/std_rule_cases/AL11.yml`:

```yaml
rule: AL11

test_fail_alias_too_long:
  fail_str: |
    SELECT
      users.id,
      customers_customers_customers.first_name,
      customers_customers_customers.last_name,
      COUNT(latest_orders.user_id)
    FROM users
    JOIN customers as customers_customers_customers on users.id = customers_customers_customers.user_id
    JOIN orders as latest_orders on users.id = latest_orders.user_id;
  configs:
    rules:
      aliasing.length:
        max_alias_length: 8
```

### Summary
- **Rule File**: `src/sqlfluff/rules/aliasing/AL11.py`
- **Registration**: Added to `get_rules` in `__init__.py`
- **Configuration**: Added `max_alias_length = 8` to `default_config.cfg`
- **Test Case**: Created in `test/fixtures/rules/std_rule_cases/AL11.yml`