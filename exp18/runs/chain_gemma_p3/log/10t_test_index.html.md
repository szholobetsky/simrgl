# 10t_test_index.html  (36 s, prompt 153 t, answer 219 t)
model: gemma4:e4b

## system
Write the automated tests of the file templates/index.html, from its card below, in the language and the
usual test framework of the task. One test per behaviour the card states, the failures too; each
test checks the exact result the card names. The tests run against the real file, they do not
rewrite it. Output: a line FILE: <path of the test file>, then the test file in one code block.

## user
The card of templates/index.html:
## templates/index.html

**Imports:**
None.

**Functions/Methods/Classes/Routes/Handlers:**
None.

**Signatures and Steps:**
None.

## answer
FILE: tests/templates/index_html_test.py
```python
import pytest
from pathlib import Path

# Assuming the test runner can access the file system and the template file exists
# We will test the content directly as there are no functions/methods/routes to test.

def test_index_html_content_is_present():
    """
    Tests that the templates/index.html file exists and has content.
    (Since no specific content is mandated, we check for basic existence and non-emptiness)
    """
    file_path = Path("templates/index.html")
    assert file_path.exists()
    content = file_path.read_text()
    assert len(content) > 0, "templates/index.html should not be empty."

# Since the card specifies "None" for all behaviors, there are no specific functional tests to write.
# The tests above cover the basic requirement of checking the file's existence and content integrity.
```
