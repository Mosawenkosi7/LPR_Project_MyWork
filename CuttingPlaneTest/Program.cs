using System;
using Solver.Core.Models;
using Solver.Core.Interfaces;
using Solver.Integer.CuttingPlane;

/// <summary>
/// Simple test program to demonstrate the Cutting Plane algorithm
/// </summary>
class Program
{
    static void Main()
    {
        Console.WriteLine("=== Cutting Plane Algorithm Test ===\n");

        // Create a simple integer programming problem
        // Maximize: 3x1 + 2x2
        // Subject to:
        //   x1 + x2 <= 3.5
        //   2x1 + x2 <= 5.5
        //   x1, x2 >= 0, integer
        
        var model = new LpModel
        {
            ProblemSense = Sense.Max,
            C = new double[] { 3.0, 2.0 },
            A = new double[][]
            {
                new double[] { 1.0, 1.0 },  // x1 + x2 <= 3.5
                new double[] { 2.0, 1.0 }   // 2x1 + x2 <= 5.5
            },
            RelOps = new RelOp[] { RelOp.Le, RelOp.Le },
            B = new double[] { 3.5, 5.5 },
            VarSigns = new VarSign[] { VarSign.Int, VarSign.Int },
            Name = "Simple_IP_Test"
        };

        Console.WriteLine("Problem:");
        Console.WriteLine("Maximize: 3x1 + 2x2");
        Console.WriteLine("Subject to:");
        Console.WriteLine("  x1 + x2 <= 3.5");
        Console.WriteLine("  2x1 + x2 <= 5.5");
        Console.WriteLine("  x1, x2 >= 0, integer");
        Console.WriteLine();

        // Solve using cutting plane algorithm
        var solver = new CuttingPlaneSolver();
        var options = new SolverOptions 
        { 
            Verbose = true,
            MaxIterations = 10,
            OutputFile = "/workspace/cutting_plane_log.txt"
        };

        Console.WriteLine("Solving with Cutting Plane Algorithm...\n");
        
        var result = solver.Solve(model, options);

        Console.WriteLine("\n=== RESULTS ===");
        Console.WriteLine($"Status: {result.Status}");
        Console.WriteLine($"Objective Value: {result.ObjectiveValue:F6}");
        
        if (result.X != null)
        {
            Console.WriteLine("Solution:");
            for (int i = 0; i < result.X.Length; i++)
            {
                Console.WriteLine($"  x{i+1} = {result.X[i]:F6}");
            }
        }

        if (!string.IsNullOrEmpty(result.LogPath))
        {
            Console.WriteLine($"\nDetailed log written to: {result.LogPath}");
        }

        Console.WriteLine("\n=== Test completed ===");
    }
}
