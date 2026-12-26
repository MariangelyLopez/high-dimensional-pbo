import torch
from botorch.test_functions.synthetic import Hartmann
from test_funcs import (Rastrigin, Ackley, Alpine02, Michalewicz,Salomon,Schwefel22,Step)

class BenchmarkWrapper:
    def __init__(self, benchmark_name, **kwargs):
        """
        Dynamically instantiates and wraps different benchmarks.
        """
        self.name = benchmark_name
        self.dim = None
        self.benchmark = None
        self.bounds = None
        self.max = None
        
        #Dynamically Instantiate the underlying Benchmark
        if "Guacamol" in benchmark_name:
            from guacamol_task import GuacamolObjective
            task_id = kwargs.get("guacamol_task_id", "adip")
            self.benchmark = GuacamolObjective(guacamol_task_id=task_id)
            self.dim = self.benchmark.dim
            self.display_name = f"Guacamol_{self.benchmark.__class__.__name__}_{task_id}"
            self.max = 1 #taken from "Local Latent Space Bayesian Optimization over Structured Inputs" section 5.2
            
        elif benchmark_name == "svm":
            from svm import SVM
            self.benchmark = SVM()
            self.dim = self.benchmark.dim
            self.display_name = "svm"
            self.max = 0 #negated RMSE maximum 

        elif benchmark_name == "Rover":
            from rover import Rover
            self.benchmark = Rover(0.0)
            self.dim = self.benchmark.dim 
            self.display_name = "Rover"
            self.max = 5.0

        elif benchmark_name == "Hartmann":
            from botorch.test_functions.synthetic import Hartmann
            self.benchmark = Hartmann()
            self.dim = 6
            self.display_name = "Hartmann"
            self.max = 3.32237

        elif benchmark_name == "Cola":
            from test_funcs import Cola
            self.benchmark = Cola()
            self.dim = self.benchmark.dim
            self.display_name = "Cola"
            # Normalization Setup
            self.benchmark.init_normalize_X()
            self.benchmark.init_normalize_Y()
            self.max = 1607.73849331

        elif benchmark_name == "Alpine1":
            self.dim = 7
            self.benchmark = "analytic_internal" 
            self.display_name = "Alpine1"
            self.max = 0

        elif benchmark_name == "Rastrigin":
            self.benchmark = Rastrigin(dim=20)
            self.dim = 20
            self.display_name = "Rastrigin"
            self.max = 0.0

        elif benchmark_name == "Ackley":
            self.benchmark = Ackley(dim=100)
            self.dim = 100
            self.display_name = "Ackley"
            self.max = 0.0

        elif benchmark_name == "Alpine02":
            self.benchmark = Alpine02(dim=2)
            self.dim = 2
            self.display_name = "Alpine2"
            self.max = 6.12950389113

        elif benchmark_name == "Michalewicz":
            self.benchmark = Michalewicz(dim=2)
            self.dim = 2
            self.display_name = "Michalewicz"
            self.max = 1.8013

        elif benchmark_name == "Salomon":
            self.benchmark = Salomon(dim=8)
            self.dim = 8
            self.display_name = "Salomon"
            self.max = 0.0

        elif benchmark_name == "Schwefel22":
            self.benchmark == Schwefel22(dim=50)
            self.dim = 50
            self.display_name = "Schwefel22"
            self.max = 0.0

        elif benchmark_name == "Step":
            self.benchmark == Step(dim=20)
            self.dim = 20
            self.display_name = "Step"
            self.max = -0.25 * self.dim

        
        else:
            raise ValueError(f"Unknown benchmark: {benchmark_name}")
            
        # Define the unified [0, 1] bounds for BoTorch optimization
        if benchmark_name == "Guacamol":
            self.bounds = self.benchmark.bounds.to(torch.float64)

        self.bounds = torch.tensor([[0.0] * self.dim, [1.0] * self.dim], dtype=torch.float64)

    def __call__(self, X_tensor):
        """
        The universal objective wrapper function. 
        Accepts normalized X in [0, 1] and returns a 1D Torch Tensor.
        """
        if "Guacamol" in self.name:
            # Scale from [0, 1] to VAE latent space [-8, 8]
            #X_scaled = (X_tensor * 16.0) - 8.0
            with torch.no_grad():
                y_tensor = self.benchmark(X_tensor)
            return y_tensor.to(torch.float64)

        elif self.name == "Rover":
            with torch.no_grad():
                y_tensor = self.benchmark(X_tensor)
            return y_tensor.to(torch.float64)

        elif self.name == "Cola":
            X_np = X_tensor.detach().numpy()
            # Negate because BoTorch maximizes, test_funcs minimizes
            y_np = -self.benchmark.f(X_np) #we use f() because Cola inherits from TestFunction(); revise test_funcs.py
            return torch.tensor(y_np, dtype=torch.float64)
        
        elif self.name == "Hartmann":
            hartmann = Hartmann()
            objective_X = -hartmann.evaluate_true(X_tensor)
            return objective_X.clone().detach().to(torch.float64)

        elif self.name == "Alpine1":
            # Scale X from [0, 1] to [-10.0, 10.0]
            X_unnorm = 20.0 * X_tensor - 10.0
            
            with torch.no_grad():
                # Apply the analytic objective function
                y_tensor = -torch.abs(X_unnorm * torch.sin(X_unnorm) + 0.1 * X_unnorm).sum(dim=-1)
                
            return y_tensor.to(torch.float64)

        elif self.name == "Alpine02":
    # Scale X from [0, 1] to [0, 10]
            X_unnorm = 10.0 * X_tensor

            with torch.no_grad():
                y_tensor = -(torch.sqrt(X_unnorm) * torch.sin(X_unnorm)).prod(dim=-1)
            return y_tensor.to(torch.float64)

        elif self.name == "Ackley":
    # Scale X from [0, 1] to [-10, 30]
            X_unnorm = 40.0 * X_tensor - 10.0
            a, b, c = 20.0, 0.2, 2.0 * torch.pi

            with torch.no_grad():
                term1 = -a * torch.exp(-b * torch.sqrt((X_unnorm ** 2).mean(dim=-1)))
                term2 = -torch.exp(torch.cos(c * X_unnorm).mean(dim=-1))
                f = term1 + term2 + a + torch.e
                y_tensor = -f

            return y_tensor.to(torch.float64)
        
        elif self.name == "Rastrigin":

            dim = X_tensor.shape[-1]

            lb = torch.full(
                (dim,), -5.12,
                device=X_tensor.device,
                dtype=X_tensor.dtype)

            ub = torch.full(
                (dim,), 5.12,
                device=X_tensor.device,
                dtype=X_tensor.dtype)

    # Desnormalización [0,1] -> [-5.12,5.12]
            X_unnorm = lb + (ub - lb) * X_tensor

            with torch.no_grad():

                f = 10.0 * dim + (X_unnorm**2
                                  - 10.0 * torch.cos(2.0 * torch.pi * X_unnorm)
                                  ).sum(dim=-1)

                y_tensor = -f

            return y_tensor.to(torch.float64)

        elif self.name == "Michalewicz":
            m = 10.0
            X_unnorm = torch.pi * X_tensor                # [0,1] -> [0, pi]
            i = torch.arange(1, X_tensor.shape[-1] + 1, device=X_tensor.device, dtype=X_tensor.dtype)

            with torch.no_grad():
                f = -(torch.sin(X_unnorm) * torch.sin(i * X_unnorm ** 2 / torch.pi) ** (2 * m)).sum(dim=-1)
                y_tensor = -f                             # negate for maximization

            return y_tensor.to(torch.float64)

        elif self.name == "Salomon":
        # Scale X from [0, 1] to [-100, 50]
            X_unnorm = 150.0 * X_tensor - 100.0

            with torch.no_grad():
                r = torch.sqrt((X_unnorm ** 2).sum(dim=-1))
                y_tensor = -(1 - torch.cos(2 * torch.pi * r) + 0.1 * r)

            return y_tensor.to(torch.float64)

        elif self.name == "Schwefel22":
            # Scale X from [0, 1] to [-5, 10]
                    X_unnorm = 15.0 * X_tensor - 5.0
        
                    with torch.no_grad():
                        a = X_unnorm.abs()
                    y_tensor = -(a.sum(dim=-1) + a.prod(dim=-1))
        
                    return y_tensor.to(torch.float64)

        elif self.name == "Step":
    # Scale X from [0, 1] to [-5, 5]
            X_unnorm = 10.0 * X_tensor - 5.0

            with torch.no_grad():
                y_tensor = -((torch.floor(X_unnorm) + 0.5) ** 2).sum(dim=-1)

            return y_tensor.to(torch.float64)

        elif self.name == "svm":
            with torch.no_grad():
                # evaluate_true returns raw RMSE. Negate it for BoTorch maximization.
                objective_X = -self.benchmark.evaluate_true(X_tensor)
            return objective_X.clone().detach().to(torch.float64)
