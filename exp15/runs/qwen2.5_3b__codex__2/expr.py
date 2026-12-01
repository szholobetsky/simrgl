import calc

def expr(a=1, b=5, c=6):
    return calc.sub(calc.mult(b, b), calc.mult(4, calc.mult(a, c)))
