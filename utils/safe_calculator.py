"""
Safe calculator for evaluating mathematical expressions.

Uses ast.parse for safe evaluation of expressions without using eval().
"""
import ast
import operator
from typing import Union


# Allowed operations
ALLOWED_OPERATIONS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _eval_node(node: ast.AST) -> Union[int, float]:
    """
    Recursively evaluates an AST node.

    Args:
        node: Abstract syntax tree node

    Returns:
        Evaluation result

    Raises:
        ValueError: If an unsupported operation is encountered
        TypeError: If node type is not supported
    """
    if isinstance(node, ast.Constant):  # Python 3.8+
        return node.value
    elif isinstance(node, ast.Num):  # Python 3.7 and below
        return node.n
    elif isinstance(node, ast.BinOp):
        op_type = type(node.op)
        if op_type not in ALLOWED_OPERATIONS:
            raise ValueError(f"Operation {op_type.__name__} is not allowed")
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        return ALLOWED_OPERATIONS[op_type](left, right)
    elif isinstance(node, ast.UnaryOp):
        op_type = type(node.op)
        if op_type not in ALLOWED_OPERATIONS:
            raise ValueError(f"Unary operation {op_type.__name__} is not allowed")
        operand = _eval_node(node.operand)
        return ALLOWED_OPERATIONS[op_type](operand)
    else:
        raise TypeError(f"Unsupported node type: {type(node).__name__}")


def safe_calculate(expression: str) -> str:
    """
    Safely evaluates a mathematical expression.

    Supports basic mathematical operations: +, -, *, /, //, %, **
    Does not support variables, functions, or imports.

    Args:
        expression: Mathematical expression as string

    Returns:
        Calculation result as string or error message

    Examples:
        >>> safe_calculate("2 + 2")
        'Result: 4'
        >>> safe_calculate("10 / 2")
        'Result: 5.0'
        >>> safe_calculate("2 ** 3")
        'Result: 8'
        >>> safe_calculate("import os")
        'Error: Invalid expression'
    """
    try:
        # Strip whitespace
        expression = expression.strip()

        # Parse expression to AST
        node = ast.parse(expression, mode='eval')

        # Check that it's an Expression node
        if not isinstance(node, ast.Expression):
            return "Error: Invalid expression"

        # Evaluate result
        result = _eval_node(node.body)

        return f"Result: {result}"

    except SyntaxError:
        return "Error: Syntax error in expression"
    except ValueError as e:
        return f"Error: {str(e)}"
    except TypeError as e:
        return f"Error: {str(e)}"
    except ZeroDivisionError:
        return "Error: Division by zero"
    except Exception as e:
        return f"Error in expression: {type(e).__name__}"


if __name__ == "__main__":
    # Tests
    test_expressions = [
        "2 + 2",
        "10 - 5",
        "3 * 4",
        "15 / 3",
        "17 // 5",
        "17 % 5",
        "2 ** 8",
        "(2 + 3) * 4",
        "100 / (5 * 2)",
        "-5 + 10",
        "import os",  # Should return error
        "print('hello')",  # Should return error
    ]

    print("Testing safe_calculate:")
    print("=" * 50)
    for expr in test_expressions:
        result = safe_calculate(expr)
        print(f"{expr:20s} => {result}")
