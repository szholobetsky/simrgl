with open("calc.py", "r", encoding="utf-8") as file:
    calc_code = file.read()

import sys
sys.path.append('.')

from calc import add, sub, mult

def main():
    a = 1
    b = 5
    c = 6
    result = sub(mult(b, b), mult(4, mult(a, c)))
    print(result)

if __name__ == "__main__":
    main()
