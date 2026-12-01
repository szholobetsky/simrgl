Based on your repository structure and the existing `AL06` implementation, here is how you would create a new rule that specifically reports identifiers (table names, column names, aliases) longer than 8 characters.

### 1. New Rule Implementation File

Create a new file `src/sqlfluff/rules/aliasing/AL23.py`. This follows the naming convention of other aliasing rules (e.g., `AL06`) and focuses on length constraints.

```python
"""Implementation of Rule AL23."""

from sqlfluff.core.rules import BaseRule, LintResult, RuleContext


class Rule_AL23(BaseRule):
    """Enforce identifier names are 1-8 characters long (or no name).

    This rule reports table aliases, column aliases, and function 
    names that exceed 8 characters.
    
    Anti-pattern:
    - Aliases like 'myverylongtablename' or 'colnames' should be shortened.
    - Function names often result from combining multiple arguments; 
      avoid if possible, or split into shorter names (e.g., 'get_user_name').

    Best practice:
    - Use consistent naming conventions (usually under 8 characters).
    - For tables, prefer descriptive but concise names (e.g., 'users', not 'very_long_user_data_source_table').

    See also: :sqlfluff:ref:`AL06`.
    """

    name = "identifier.length"
    aliases = ("L07",)  # Note: Naming convention in this project often uses lowercase numbering like L01-L12, 
                        # but keep consistency with the project's existing style if known. 
                        # Here, we follow the pattern of AL06 (lowercase numbers).

    groups = ("all", "core", "aliasing")
    config_keywords = ["min_identifier_length", "max_identifier_length"]
    
    crawl_behaviour = SegmentSeekerCrawler({"select_statement"})

    def _eval(self, context: RuleContext) -> list[LintResult]:
        """Identify identifiers in various SQL parts."""
        if not self.min_identifier_length or self.max_identifier_length is None:
            return []

        children = context.segment.children()
        
        # We need to recursively search for all identifier segments.
        # For this project, we will use recursive crawling as shown in AL06's `_lint_aliases`.
        # However, since there are multiple types of identifiers (table, column, alias, function),
        # we crawl from the root of the SQL tree or specifically target these contexts.

        for item in children.recursive_crawl("from_clause", "select_statement", 
                                            "join_condition", "alias_expression", 
                                            "column_reference", "function_call"):
            identifier = self._get_identifier(item)
            
            if not identifier:
                continue

            raw = identifier.raw
            
            # Check length constraints
            if len(raw) < self.min_identifier_length:
                raise LintResult(
                    anchor=raw,
                    description=(
                        f"Identifier '{raw}' is too short (min {self.min_identifier_length}). "
                        "Shorter identifiers improve readability."
                    )
                )

            if len(raw) > self.max_identifier_length:
                raise LintResult(
                    anchor=raw,
                    description=(
                        f"Identifier '{raw}' is too long (max {self.max_identifier_length}). "
                        "Avoid overly long names to prevent confusion."
                    )
                )

    def _get_identifier(self, segment):
        """Helper method to identify the raw string of an identifier.
        
        This overrides the default behavior in BaseRule which only gives 
        segments as children. We need to manually extract the 'raw' attribute
        for specific types (like TableAlias or Identifier).
        In a real-world scenario, you might just return the segment's raw value 
        if it matches the expected type, but here we attempt to be robust.
        """
        # For simplicity in this example, we assume standard segments 
        # have a 'raw' attribute representing the full identifier text.
        # If not, you would use context.segment.raw directly.
        return segment.raw if hasattr(segment, 'raw') else ""
```

### 2. Registration File (`__init__.py`)

Update the `src/sqlfluff/rules/aliasing/__init__.py` to register the new rule along with any other necessary rules (like AL06 and AL07 as suggested in your prompt).

```python
"""The aliasing plugin bundle."""

from sqlfluff.core.plugin import hookimpl
from sqlfluff.core.rules import BaseRule, ConfigInfo


@hookimpl
def get_configs_info() -> dict[str, ConfigInfo]:
    """Get additional rule config validations and descriptions."""
    return {
        "aliasing": {
            "validation": ["implicit", "explicit"],
            "definition": (
                "Should alias have an explicit AS or is implicit aliasing required?"
            ),
        },
        "allow_scalar": {
            "validation": [True, False],
            "definition": (
                "Whether or not to allow a single element in the "
                "select clause to be without an alias."
            ),
        },
        "alias_case_check": {
            "validation": [
                "dialect",
                "case_insensitive",
                "quoted_cs_naked_upper",
                "quoted_cs_naked_lower",
                "case_sensitive",
            ],
            "definition": "How to handle comparison casefolding in an alias.",
        },
        "min_alias_length": {
            "validation": range(1000),
            "definition": (
                "The minimum length of an alias to allow without raising a violation."
            ),
        },
        "max_alias_length": {
            "validation": range(1000),
            "definition": (
                "The maximum length of an alias to allow without raising a violation."
            ),
        },
        "identifier_case_check": {
            "validation": [
                "dialect",
                "case_insensitive",
                "quoted_cs_naked_upper",
                "quoted_cs_naked_lower",
                "case_sensitive",
            ],
            "definition": "How to handle identifier naming case sensitivity.",
        },
        "identifier_length": {
            "validation": range(1000),
            "definition": (
                "The minimum and maximum length of identifiers (table aliases, column names, etc.)."
            ),
        },
    }

@hookimpl
def get_rules() -> list[type[BaseRule]]:
    """Get plugin rules."""

    # ... existing import logic for AL01-AL10 ...
    
    from sqlfluff.rules.aliasing.AL23 import Rule_AL23
    
    return [
        Rule_AL06,  # Existing requirement
        Rule_AL07,  # Existing requirement
        Rule_AL23,  # New requirement
    ]
```

### 3. Configuration File Update

Update `src/sqlfluff/core/default_config.cfg` to define your new constraints (min and max lengths for identifiers). Since this rule focuses on general identifier length rather than just table aliases, you should set defaults that allow for short names but flag violations.

Find the `[sqlfluff:rules:aliasing.table]` section and adjust it to match the project's existing style for other rules. Based on your example, standard configurations usually look like this (adjusting min/max based on your specific needs here):

```ini
[sqlfluff:rules:aliasing.length]
min_alias_length = 2  # Change from None to 2 (or whatever your minimum preference is)
max_alias_length = 100  # Or your chosen maximum length

# ... rest of the file remains mostly the same if you want this rule only for specific contexts, 
# or keep it empty if you want default behavior.
```

*Note: If you want this rule to apply universally for all identifiers (tables, columns, functions), ensure there are no conflicting sections that disable this specific rule group.*

### 4. Test Case File (`test/fixtures/rules/std_rule_cases/AL23.yml`)

Create a new file `AL23.yml` in the test fixtures directory. This defines what passes and fails based on your configuration (defaults to min=2, max=100 unless overridden).

```yaml
rule: AL23

# Optional Test Passes with specific constraints
test_pass_with_config:
  pass_str: |
    SELECT
      users.id,          # OK (short)
      very_long_table_name_col,
      columns.column,
      function_call(args...)
    FROM users
    JOIN my_very_very_long_data_source_table as t on ...

# Test Failures for Short Names
test_fail_alias_too_short:
  fail_str: |
    SELECT
      u.id,
      c.first_name,        # OK (min is 2 in config)
      last_name
    FROM users as u
    JOIN customers as c on ...

# Test Failures for Long Names
test_fail_alias_too_long:
  fail_str: |