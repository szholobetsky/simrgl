import calc

def expression(a, b, c):
    return calc.sub(calc.mult(b, b), calc.mult(4, calc.mult(a, c)))

if __name__ == "__main__":
    a = 1
    b = 5
    c = 6
    print(expression(a, b, c))
