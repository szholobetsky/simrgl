def divide(a, b):
    if b != 0:
        return a / b
    else:
        return None

if __name__ == "__main__":
    print(divide(10, 2))
    print(divide(5, 0))
