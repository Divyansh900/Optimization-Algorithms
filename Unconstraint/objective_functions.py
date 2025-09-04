import numpy as np
import math


# =============================================================================
# BASE CLASS FOR OPTIMIZATION FUNCTIONS
# =============================================================================

class OptimizationFunction:
    """Base class for optimization test functions"""

    def __init__(self):
        self.name = self.__class__.__name__
        self.dim = None
        self.optimum = None
        self.min_val = None
        self.description = ""
        self.algorithm_notes = ""

    def __call__(self, x):
        """Make the class callable like a function"""
        return self.evaluate(x)

    def evaluate(self, x):
        """Evaluate the function at point x"""
        raise NotImplementedError("Subclasses must implement evaluate method")

    def info(self):
        """Return function information"""
        return {
            'name': self.name,
            'dim': self.dim,
            'optimum': self.optimum,
            'min_val': self.min_val,
            'description': self.description,
            'algorithm_notes': self.algorithm_notes
        }


# =============================================================================
# SIMPLE FUNCTIONS (Good for initial testing and debugging)
# =============================================================================

class Quadratic1D(OptimizationFunction):
    """Simple 1D quadratic: f(x) = x^2"""

    def __init__(self):
        super().__init__()
        self.dim = 1
        self.optimum = [0]
        self.min_val = 0
        self.description = "Simple 1D quadratic function"
        self.algorithm_notes = "Convex, single global minimum. Compatible with all algorithms. Good for basic line search testing."

    def evaluate(self, x):
        return x[0] ** 2


class Quadratic2D(OptimizationFunction):
    """Simple 2D quadratic: f(x,y) = x^2 + y^2"""

    def __init__(self):
        super().__init__()
        self.dim = 2
        self.optimum = [0, 0]
        self.min_val = 0
        self.description = "Simple 2D quadratic function with spherical contours"
        self.algorithm_notes = "Convex, condition number = 1. Compatible with all algorithms. Spherical contours make it easy."

    def evaluate(self, x):
        return x[0] ** 2 + x[1] ** 2


class QuadraticElliptic(OptimizationFunction):
    """Elliptic quadratic: f(x,y) = x^2 + 100*y^2"""

    def __init__(self):
        super().__init__()
        self.dim = 2
        self.optimum = [0, 0]
        self.min_val = 0
        self.description = "Ill-conditioned elliptic quadratic function"
        self.algorithm_notes = "Convex but ill-conditioned (condition number = 100). Tests performance on elongated contours. CG should outperform steepest descent significantly."

    def evaluate(self, x):
        return x[0] ** 2 + 100 * x[1] ** 2


class BoothFunction(OptimizationFunction):
    """Booth function: f(x,y) = (x + 2y - 7)^2 + (2x + y - 5)^2"""

    def __init__(self):
        super().__init__()
        self.dim = 2
        self.optimum = [1, 3]
        self.min_val = 0
        self.description = "Booth function - convex with single global minimum"
        self.algorithm_notes = "Convex, good for testing convergence. Compatible with all algorithms."

    def evaluate(self, x):
        return (x[0] + 2 * x[1] - 7) ** 2 + (2 * x[0] + x[1] - 5) ** 2


class BealeFunction(OptimizationFunction):
    """Beale function: non-convex with single global minimum"""

    def __init__(self):
        super().__init__()
        self.dim = 2
        self.optimum = [3, 0.5]
        self.min_val = 0
        self.description = "Beale function - non-convex but well-behaved"
        self.algorithm_notes = "Non-convex but well-behaved. May challenge line search with poor initial points."

    def evaluate(self, x):
        term1 = (1.5 - x[0] + x[0] * x[1]) ** 2
        term2 = (2.25 - x[0] + x[0] * x[1] ** 2) ** 2
        term3 = (2.625 - x[0] + x[0] * x[1] ** 3) ** 2
        return term1 + term2 + term3


# =============================================================================
# MEDIUM COMPLEXITY FUNCTIONS
# =============================================================================

class HimmelblauFunction(OptimizationFunction):
    """Himmelblau's function: f(x,y) = (x^2 + y - 11)^2 + (x + y^2 - 7)^2"""

    def __init__(self):
        super().__init__()
        self.dim = 2
        self.optimum = "multiple"  # Four global minima
        self.min_val = 0
        self.description = "Himmelblau's function with four global minima"
        self.algorithm_notes = "Four global minima, all with f = 0. Non-convex, tests algorithm's ability to find local minima. Starting point determines which minimum is found."

    def evaluate(self, x):
        return (x[0] ** 2 + x[1] - 11) ** 2 + (x[0] + x[1] ** 2 - 7) ** 2


class GoldsteinPriceFunction(OptimizationFunction):
    """Goldstein-Price function: highly non-convex"""

    def __init__(self):
        super().__init__()
        self.dim = 2
        self.optimum = [0, -1]
        self.min_val = 3
        self.description = "Goldstein-Price function - highly non-convex with multiple local minima"
        self.algorithm_notes = "Multiple local minima, challenging for optimization. May require good line search to avoid getting stuck."

    def evaluate(self, x):
        term1 = 1 + (x[0] + x[1] + 1) ** 2 * (
                    19 - 14 * x[0] + 3 * x[0] ** 2 - 14 * x[1] + 6 * x[0] * x[1] + 3 * x[1] ** 2)
        term2 = 30 + (2 * x[0] - 3 * x[1]) ** 2 * (
                    18 - 32 * x[0] + 12 * x[0] ** 2 + 48 * x[1] - 36 * x[0] * x[1] + 27 * x[1] ** 2)
        return term1 * term2


class McCormickFunction(OptimizationFunction):
    """McCormick function: f(x,y) = sin(x+y) + (x-y)^2 - 1.5*x + 2.5*y + 1"""

    def __init__(self):
        super().__init__()
        self.dim = 2
        self.optimum = [-0.54719, -1.54719]
        self.min_val = -1.9133
        self.description = "McCormick function with trigonometric terms"
        self.algorithm_notes = "Non-convex with trigonometric terms. Bounded domain: -1.5 ≤ x ≤ 4, -3 ≤ y ≤ 4."

    def evaluate(self, x):
        return np.sin(x[0] + x[1]) + (x[0] - x[1]) ** 2 - 1.5 * x[0] + 2.5 * x[1] + 1


class SchafferN2Function(OptimizationFunction):
    """Schaffer function N.2: highly multimodal"""

    def __init__(self):
        super().__init__()
        self.dim = 2
        self.optimum = [0, 0]
        self.min_val = 0
        self.description = "Schaffer function N.2 - highly oscillatory and multimodal"
        self.algorithm_notes = "Highly oscillatory, many local minima. Challenging for gradient-based methods due to oscillations. May cause issues with finite difference gradients."

    def evaluate(self, x):
        numerator = np.sin(x[0] ** 2 - x[1] ** 2) ** 2 - 0.5
        denominator = (1 + 0.001 * (x[0] ** 2 + x[1] ** 2)) ** 2
        return 0.5 + numerator / denominator


# =============================================================================
# COMPLEX FUNCTIONS (Challenging test cases)
# =============================================================================

class Rosenbrock2D(OptimizationFunction):
    """Rosenbrock function (2D): f(x,y) = 100(y-x^2)^2 + (1-x)^2"""

    def __init__(self):
        super().__init__()
        self.dim = 2
        self.optimum = [1, 1]
        self.min_val = 0
        self.description = "Classic 2D Rosenbrock function with banana-shaped valley"
        self.algorithm_notes = "Non-convex, banana-shaped valley. Classic challenge: steep sides, flat valley floor. CG often outperforms steepest descent here."

    def evaluate(self, x):
        return 100 * (x[1] - x[0] ** 2) ** 2 + (1 - x[0]) ** 2


class RosenbrockND(OptimizationFunction):
    """Extended Rosenbrock function (N-D): sum of 2D Rosenbrock terms"""

    def __init__(self):
        super().__init__()
        self.dim = "variable"
        self.optimum = "ones"  # [1, 1, ..., 1]
        self.min_val = 0
        self.description = "Extended Rosenbrock function for arbitrary dimensions"
        self.algorithm_notes = "Scales to arbitrary dimensions. Each pair of variables forms a Rosenbrock valley. Increasingly difficult with higher dimensions."

    def evaluate(self, x):
        n = len(x)
        return sum(100 * (x[i + 1] - x[i] ** 2) ** 2 + (1 - x[i]) ** 2 for i in range(n - 1))


class RastriginFunction(OptimizationFunction):
    """Rastrigin function: f(x) = A*n + sum(x_i^2 - A*cos(2*pi*x_i))"""

    def __init__(self):
        super().__init__()
        self.dim = "variable"
        self.optimum = "zeros"  # [0, 0, ..., 0]
        self.min_val = 0
        self.description = "Rastrigin function - highly multimodal with many local minima"
        self.algorithm_notes = "NOT suitable for gradient-based methods in general. Finite differences will be very noisy due to oscillations. Better suited for global optimization methods."

    def evaluate(self, x):
        A = 10
        n = len(x)
        return A * n + sum(xi ** 2 - A * np.cos(2 * np.pi * xi) for xi in x)


class GriewankFunction(OptimizationFunction):
    """Griewank function: multimodal with decreasing difficulty"""

    def __init__(self):
        super().__init__()
        self.dim = "variable"
        self.optimum = "zeros"  # [0, 0, ..., 0]
        self.min_val = 0
        self.description = "Griewank function - multimodal with decreasing difficulty at larger scales"
        self.algorithm_notes = "Combines quadratic and cosine terms. Becomes nearly quadratic for |x_i| >> 1. May cause numerical issues with finite differences."

    def evaluate(self, x):
        sum_term = sum(xi ** 2 for xi in x) / 4000
        prod_term = np.prod([np.cos(xi / np.sqrt(i + 1)) for i, xi in enumerate(x)])
        return sum_term - prod_term + 1


class AckleyFunction(OptimizationFunction):
    """Ackley function: highly multimodal exponential function"""

    def __init__(self):
        super().__init__()
        self.dim = "variable"
        self.optimum = "zeros"  # [0, 0, ..., 0]
        self.min_val = 0
        self.description = "Ackley function - highly multimodal with exponential and trigonometric terms"
        self.algorithm_notes = "Nearly flat outer region, many local minima. Very challenging for local optimization methods. Finite differences may be inaccurate due to rapid oscillations."

    def evaluate(self, x):
        n = len(x)
        sum1 = sum(xi ** 2 for xi in x)
        sum2 = sum(np.cos(2 * np.pi * xi) for xi in x)
        return -20 * np.exp(-0.2 * np.sqrt(sum1 / n)) - np.exp(sum2 / n) + 20 + np.e


class StyblinskiTangFunction(OptimizationFunction):
    """Styblinski-Tang function: f(x) = 0.5 * sum(x_i^4 - 16*x_i^2 + 5*x_i)"""

    def __init__(self):
        super().__init__()
        self.dim = "variable"
        self.optimum = "special"  # x_i ≈ -2.903534 for all i
        self.min_val = "variable"  # ≈ -39.16617*n
        self.description = "Styblinski-Tang function - non-convex with many local minima"
        self.algorithm_notes = "Global minimum at x_i ≈ -2.903534 with f ≈ -39.16617*n. Good test for algorithms' ability to escape local minima."

    def evaluate(self, x):
        return 0.5 * sum(xi ** 4 - 16 * xi ** 2 + 5 * xi for xi in x)


class SchwefelFunction(OptimizationFunction):
    """Schwefel function: highly multimodal with deceptive global minimum"""

    def __init__(self):
        super().__init__()
        self.dim = "variable"
        self.optimum = "special"  # x_i ≈ 420.9687 for all i
        self.min_val = 0
        self.description = "Schwefel function - highly multimodal with deceptive global minimum"
        self.algorithm_notes = "Very deceptive: global minimum far from local minima. Second-best local minima are far from global minimum. Extremely challenging for local optimization."

    def evaluate(self, x):
        n = len(x)
        return 418.9829 * n - sum(xi * np.sin(np.sqrt(abs(xi))) for xi in x)


class ZakharovFunction(OptimizationFunction):
    """Zakharov function: f(x) = sum(x_i^2) + (0.5*sum(i*x_i))^2 + (0.5*sum(i*x_i))^4"""

    def __init__(self):
        super().__init__()
        self.dim = "variable"
        self.optimum = "zeros"  # [0, 0, ..., 0]
        self.min_val = 0
        self.description = "Zakharov function - convex but ill-conditioned"
        self.algorithm_notes = "Convex but with increasing condition number with dimension. Tests algorithm performance on ill-conditioned problems."

    def evaluate(self, x):
        n = len(x)
        sum1 = sum(xi ** 2 for xi in x)
        sum2 = sum(i * xi for i, xi in enumerate(x, 1))
        return sum1 + (0.5 * sum2) ** 2 + (0.5 * sum2) ** 4


# =============================================================================
# FUNCTION REGISTRY AND UTILITIES
# =============================================================================

class OptimizationFunctionRegistry:
    """Registry for all optimization functions"""

    def __init__(self):
        self.functions = {
            'quadratic_1d': Quadratic1D(),
            'quadratic_2d': Quadratic2D(),
            'quadratic_elliptic': QuadraticElliptic(),
            'booth': BoothFunction(),
            'beale': BealeFunction(),
            'himmelblau': HimmelblauFunction(),
            'goldstein_price': GoldsteinPriceFunction(),
            'mccormick': McCormickFunction(),
            'schaffer_n2': SchafferN2Function(),
            'rosenbrock_2d': Rosenbrock2D(),
            'rosenbrock_nd': RosenbrockND(),
            'rastrigin': RastriginFunction(),
            'griewank': GriewankFunction(),
            'ackley': AckleyFunction(),
            'styblinski_tang': StyblinskiTangFunction(),
            'schwefel': SchwefelFunction(),
            'zakharov': ZakharovFunction()
        }

    def get_function(self, name):
        """Get a function by name"""
        if name not in self.functions:
            raise ValueError(f"Function '{name}' not found. Available functions: {list(self.functions.keys())}")
        return self.functions[name]

    def list_functions(self):
        """List all available functions"""
        return list(self.functions.keys())

    def get_functions_by_complexity(self):
        """Group functions by complexity level"""
        simple = ['quadratic_1d', 'quadratic_2d', 'quadratic_elliptic', 'booth', 'beale']
        medium = ['himmelblau', 'goldstein_price', 'mccormick', 'schaffer_n2']
        complex = ['rosenbrock_2d', 'rosenbrock_nd', 'rastrigin', 'griewank', 'ackley', 'styblinski_tang', 'schwefel',
                   'zakharov']

        return {
            'simple': {name: self.functions[name] for name in simple},
            'medium': {name: self.functions[name] for name in medium},
            'complex': {name: self.functions[name] for name in complex}
        }

    def print_function_info(self, name=None):
        """Print information about functions"""
        if name:
            if name in self.functions:
                func = self.functions[name]
                info = func.info()
                print(f"Function: {info['name']}")
                print(f"Dimension: {info['dim']}")
                print(f"Global optimum: {info['optimum']}")
                print(f"Minimum value: {info['min_val']}")
                print(f"Description: {info['description']}")
                print(f"Algorithm notes: {info['algorithm_notes']}")
                print()
            else:
                print(f"Function '{name}' not found.")
        else:
            for name, func in self.functions.items():
                info = func.info()
                print(f"{name}: {info['description']}")


# Example usage and testing
if __name__ == "__main__":
    # Create registry
    registry = OptimizationFunctionRegistry()

    print("Testing optimization functions:")
    print("=" * 50)

    # Test a few functions
    test_point_2d = np.array([0.5, -0.3])
    print(f"\nAt point {test_point_2d}:")

    # Test some 2D functions
    funcs_to_test = ['quadratic_2d', 'rosenbrock_2d', 'himmelblau']
    for func_name in funcs_to_test:
        func = registry.get_function(func_name)
        result = func(test_point_2d)
        print(f"{func_name}: {result:.6f}")

    # Test variable dimension functions
    test_point_nd = np.array([0.1, -0.2, 0.3])
    print(f"\nAt point {test_point_nd}:")

    nd_funcs = ['rosenbrock_nd', 'rastrigin', 'ackley']
    for func_name in nd_funcs:
        func = registry.get_function(func_name)
        result = func(test_point_nd)
        print(f"{func_name}: {result:.6f}")

    # Show function information
    print("\n" + "=" * 50)
    print("Function Information:")
    print("=" * 50)
    registry.print_function_info('rosenbrock_2d')
    registry.print_function_info('rastrigin')

    # Show functions by complexity
    print("\nFunctions by complexity:")
    complexity_groups = registry.get_functions_by_complexity()
    for level, funcs in complexity_groups.items():
        print(f"\n{level.upper()}:")
        for name in funcs.keys():
            print(f"  - {name}")