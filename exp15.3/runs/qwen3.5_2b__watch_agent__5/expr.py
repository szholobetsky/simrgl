import calc

def expr_eval(a: float, b: float, c: float) -> str:
    result = calc.sub(calc.mult(b, b), calc.mult(4, calc.mult(a, c)))
    print(f"sub({mult(5, 6)}, mult(4, mult(1, 6)))")

# Test the expression with a=1, b=5, c=6
expr_eval(1, 5, 6)
