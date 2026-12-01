def add(a, b):
    return a + b

def sub(a, b):
    return a - b

Current content matches expectations.

ACTION: /read calc.py
---
def add(a, b):
    return a + b

def sub(a, b):
    return a - b

def mult(a, b):
    return a * b

def divide(a, b):
    if b == 0:
        return None
    return a / b
