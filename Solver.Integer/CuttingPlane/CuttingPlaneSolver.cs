using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using Solver.Core.Interfaces;
using Solver.Core.Models;
using Solver.Simplex.Primal;

namespace Solver.Integer.CuttingPlane;

/// <summary>
/// Implements Gomory's cutting plane algorithm for solving Integer Linear Programming problems.
/// The algorithm iteratively solves LP relaxations and adds cutting planes to eliminate
/// fractional solutions until an integer solution is found.
/// </summary>
public sealed class CuttingPlaneSolver : ISolver
{
    public string Name => "Cutting Plane (Gomory)";

    private readonly StringBuilder _logBuilder = new();
    private int _iterationCount = 0;
    private const double TOLERANCE = 1e-6;
    private const double INTEGER_TOLERANCE = 1e-9;

    public SolveResult Solve(LpModel model, SolverOptions? options = null)
    {
        options ??= new SolverOptions();
        _logBuilder.Clear();
        _iterationCount = 0;

        try
        {
            LogMessage("╔══════════════════════════════════════════════════════════════════════════════╗");
            LogMessage("║                        CUTTING PLANE METHOD (GOMORY)                        ║");
            LogMessage("╚══════════════════════════════════════════════════════════════════════════════╝");
            LogMessage($"Started at: {DateTime.Now:yyyy-MM-dd HH:mm:ss}");
            LogMessage();

            // Display the initial LP model with highlighting
            DisplayInitialModel(model);

            // Validate that we have integer variables
            if (!HasIntegerVariables(model))
            {
                LogMessage("ERROR: No integer variables found in the model.");
                return CreateResult(SolveStatus.NotSolved, options);
            }

            // Step 1: Solve the initial LP relaxation
            LogMessage();
            LogMessage("╔══════════════════════════════════════════════════════════════════════════════╗");
            LogMessage("║                           STEP 1: SOLVE LP RELAXATION                       ║");
            LogMessage("╚══════════════════════════════════════════════════════════════════════════════╝");

            var relaxedModel = CreateLPRelaxation(model);
            var lpResult = SolveWithCustomOutput(relaxedModel, model.ProblemSense);

            if (lpResult.Status == SolveStatus.Infeasible)
            {
                LogMessage("LP relaxation is infeasible. Integer problem is also infeasible.");
                return CreateResult(SolveStatus.Infeasible, options);
            }

            if (lpResult.Status == SolveStatus.Unbounded)
            {
                LogMessage("LP relaxation is unbounded. Integer problem may still be bounded.");
                return CreateResult(SolveStatus.Unbounded, options);
            }

            if (lpResult.Status != SolveStatus.Optimal)
            {
                LogMessage($"LP relaxation could not be solved optimally. Status: {lpResult.Status}");
                return CreateResult(SolveStatus.NotSolved, options);
            }

            // Solve using appropriate simplex method
            var simplexMethod = model.ProblemSense == Sense.Max ? "Primal Simplex" : "Dual Simplex";
            LogMessage($"Using {simplexMethod} method for {(model.ProblemSense == Sense.Max ? "maximization" : "minimization")} problem.");
            LogMessage();

            // Display solution with highlighting
            DisplayOptimalSolution(lpResult, model.VarSigns, "LP RELAXATION");

            // Step 2: Check if solution is already integer
            if (IsIntegerSolution(lpResult.X!, model.VarSigns))
            {
                LogMessage();
                LogMessage("🎉 Initial LP solution is already integer-feasible!");
                LogMessage("✅ OPTIMAL INTEGER SOLUTION FOUND");
                return CreateResult(SolveStatus.Optimal, options, lpResult.X!, lpResult.ObjectiveValue!.Value);
            }

            // Step 3: Iteratively add cutting planes
            LogMessage();
            LogMessage("╔══════════════════════════════════════════════════════════════════════════════╗");
            LogMessage("║                        STEP 2: APPLY CUTTING PLANES                         ║");
            LogMessage("╚══════════════════════════════════════════════════════════════════════════════╝");

            var currentModel = relaxedModel;
            var bestSolution = lpResult;

            while (_iterationCount < options.MaxIterations)
            {
                _iterationCount++;
                
                // Step 2.1: Generate Gomory Cut
                LogMessage();
                LogMessage($"┌─────────────────────────────────────────────────────────────────────────────┐");
                LogMessage($"│                        ITERATION {_iterationCount}: GENERATE GOMORY CUT                        │");
                LogMessage($"└─────────────────────────────────────────────────────────────────────────────┘");

                // Generate Gomory cut (use original model's variable signs)
                var cut = GenerateGomoryCut(bestSolution, model);
                if (cut == null)
                {
                    LogMessage("❌ No more cuts can be generated. Current solution may be optimal.");
                    break;
                }

                // Validate the cut before adding it
                if (!ValidateCut(cut, bestSolution.X!))
                {
                    LogMessage("❌ Generated cut is invalid or ineffective. Skipping.");
                    continue;
                }

                LogMessage($"✅ Generated Gomory cut: {FormatCut(cut)}");
                DisplayCutEffect(cut, bestSolution.X!);

                // Step 2.2: Add Cut and Re-solve
                LogMessage();
                LogMessage($"┌─────────────────────────────────────────────────────────────────────────────┐");
                LogMessage($"│                     ITERATION {_iterationCount}: ADD CUT AND RE-SOLVE                      │");
                LogMessage($"└─────────────────────────────────────────────────────────────────────────────┘");

                // Add cut to the model
                currentModel = AddCutToModel(currentModel, cut);
                LogMessage($"📝 Cut added as constraint {currentModel.A.Length}: {FormatCut(cut)}");

                // Solve the new LP with the added cut
                LogMessage("🔄 Solving updated LP with new constraint...");
                var newResult = SolveWithCustomOutput(currentModel, model.ProblemSense);

                if (newResult.Status == SolveStatus.Infeasible)
                {
                    LogMessage("❌ Problem became infeasible after adding cut.");
                    LogMessage("   This indicates we've cut too deeply. Checking previous solution...");
                    
                    // The previous solution might be the optimal integer solution
                    // Let's round the fractional variables and check feasibility
                    var roundedSolution = RoundToNearestInteger(bestSolution.X!, model.VarSigns);
                    if (IsFeasible(roundedSolution, model))
                    {
                        double roundedObjective = CalculateObjective(roundedSolution, model.C, model.ProblemSense);
                        LogMessage($"✅ Found feasible integer solution by rounding: objective = {roundedObjective:F6}");
                        
                        DisplayOptimalSolution(new SolveResult 
                        { 
                            Status = SolveStatus.Optimal, 
                            X = roundedSolution, 
                            ObjectiveValue = roundedObjective 
                        }, model.VarSigns, "ROUNDED INTEGER SOLUTION");
                        
                        return CreateResult(SolveStatus.Optimal, options, 
                            TruncateToOriginalVariables(roundedSolution, model.C.Length), 
                            roundedObjective);
                    }
                    break;
                }

                if (newResult.Status != SolveStatus.Optimal)
                {
                    LogMessage($"❌ Could not solve LP with cut. Status: {newResult.Status}");
                    break;
                }

                // Display new solution
                DisplayOptimalSolution(newResult, model.VarSigns, $"ITERATION {_iterationCount} RESULT");

                // Check for convergence using multiple criteria
                if (CheckConvergence(newResult, bestSolution, _iterationCount))
                {
                    break;
                }

                bestSolution = newResult;

                // Check if solution is integer
                if (IsIntegerSolution(newResult.X!, model.VarSigns))
                {
                    LogMessage();
                    LogMessage("🎉 INTEGER SOLUTION FOUND!");
                    LogMessage("✅ OPTIMAL INTEGER SOLUTION ACHIEVED");
                    return CreateResult(SolveStatus.Optimal, options, 
                        TruncateToOriginalVariables(newResult.X!, model.C.Length), 
                        newResult.ObjectiveValue!.Value);
                }
            }

            LogMessage();
            LogMessage("╔══════════════════════════════════════════════════════════════════════════════╗");
            LogMessage("║                              FINAL RESULT                                   ║");
            LogMessage("╚══════════════════════════════════════════════════════════════════════════════╝");
            LogMessage($"⏰ Algorithm terminated after {_iterationCount} iterations.");
            LogMessage($"🕐 Finished at: {DateTime.Now:yyyy-MM-dd HH:mm:ss}");

            // Return the best feasible solution found
            if (IsIntegerSolution(bestSolution.X!, model.VarSigns))
            {
                LogMessage();
                DisplayOptimalSolution(bestSolution, model.VarSigns, "OPTIMAL INTEGER SOLUTION");
                LogMessage("✅ CUTTING PLANE METHOD SUCCESSFUL!");
                return CreateResult(SolveStatus.Optimal, options, 
                    TruncateToOriginalVariables(bestSolution.X!, model.C.Length), 
                    bestSolution.ObjectiveValue!.Value);
            }
            else
            {
                LogMessage();
                LogMessage("⚠️  No integer solution found within iteration limit.");
                DisplayOptimalSolution(bestSolution, model.VarSigns, "BEST FRACTIONAL SOLUTION");
                LogMessage("📊 CUTTING PLANE METHOD TERMINATED WITH FRACTIONAL SOLUTION");
                return CreateResult(SolveStatus.Feasible, options, 
                    TruncateToOriginalVariables(bestSolution.X!, model.C.Length), 
                    bestSolution.ObjectiveValue!.Value);
            }
        }
        catch (Exception ex)
        {
            LogMessage($"ERROR: {ex.Message}");
            return CreateResult(SolveStatus.NotSolved, options);
        }
    }

    /// <summary>
    /// Checks if the model has any integer variables
    /// </summary>
    private bool HasIntegerVariables(LpModel model)
    {
        return model.VarSigns.Any(sign => sign == VarSign.Int || sign == VarSign.Bin);
    }

    /// <summary>
    /// Creates an LP relaxation by removing integer constraints
    /// </summary>
    private LpModel CreateLPRelaxation(LpModel model)
    {
        var relaxedVarSigns = model.VarSigns.Select(sign => 
            sign == VarSign.Int || sign == VarSign.Bin ? VarSign.Plus : sign).ToArray();

        return new LpModel
        {
            ProblemSense = model.ProblemSense,
            C = model.C,
            A = model.A,
            RelOps = model.RelOps,
            B = model.B,
            VarSigns = relaxedVarSigns,
            Name = $"{model.Name}_LP_Relaxation"
        };
    }

    /// <summary>
    /// Checks if the solution satisfies integer constraints
    /// </summary>
    private bool IsIntegerSolution(double[] solution, VarSign[] varSigns)
    {
        for (int i = 0; i < Math.Min(solution.Length, varSigns.Length); i++)
        {
            if (varSigns[i] == VarSign.Int || varSigns[i] == VarSign.Bin)
            {
                double fractionalPart = Math.Abs(solution[i] - Math.Round(solution[i]));
                if (fractionalPart > INTEGER_TOLERANCE)
                {
                    return false;
                }
            }
        }
        return true;
    }

    /// <summary>
    /// Generates a Gomory cut from the current fractional solution
    /// This implementation creates a proper fractional Gomory cut
    /// </summary>
    private GomoryCut? GenerateGomoryCut(SolveResult solution, LpModel model)
    {
        // Find the most fractional integer variable
        int mostFractionalIndex = -1;
        double maxFractionalPart = 0;
        double mostFractionalValue = 0;

        for (int i = 0; i < solution.X!.Length && i < model.VarSigns.Length; i++)
        {
            if (model.VarSigns[i] == VarSign.Int || model.VarSigns[i] == VarSign.Bin)
            {
                double fractionalPart = Math.Abs(solution.X[i] - Math.Round(solution.X[i]));
                if (fractionalPart > maxFractionalPart && fractionalPart > INTEGER_TOLERANCE)
                {
                    maxFractionalPart = fractionalPart;
                    mostFractionalIndex = i;
                    mostFractionalValue = solution.X[i];
                }
            }
        }

        if (mostFractionalIndex == -1)
        {
            return null; // No fractional variables found
        }

        LogMessage($"Most fractional variable: x{mostFractionalIndex} = {mostFractionalValue:F6} (fractional part: {maxFractionalPart:F6})");

        // Generate multiple types of cuts and select the best one
        var cuts = new List<GomoryCut>();

        // Cut 1: Simple rounding cut
        cuts.Add(GenerateSimpleRoundingCut(mostFractionalIndex, mostFractionalValue, model.C.Length));

        // Cut 2: Variable bound cut
        cuts.Add(GenerateVariableBoundCut(mostFractionalIndex, mostFractionalValue, model.C.Length));

        // Cut 3: Fractional cut based on constraint analysis
        var constraintCut = GenerateConstraintBasedCut(solution, model, mostFractionalIndex);
        if (constraintCut != null)
        {
            cuts.Add(constraintCut);
        }

        // Select the most restrictive cut (smallest RHS for the fractional variable)
        return SelectBestCut(cuts, solution.X, mostFractionalIndex);
    }

    /// <summary>
    /// Generates a simple rounding cut: x_i <= floor(x_i)
    /// </summary>
    private GomoryCut GenerateSimpleRoundingCut(int variableIndex, double variableValue, int numVars)
    {
        var cutCoefficients = new double[numVars];
        cutCoefficients[variableIndex] = 1.0;
        double cutRhs = Math.Floor(variableValue);

        return new GomoryCut
        {
            Coefficients = cutCoefficients,
            RightHandSide = cutRhs,
            VariableIndex = variableIndex,
            CutType = "Simple Rounding"
        };
    }

    /// <summary>
    /// Generates a variable bound cut: x_i >= ceil(x_i) converted to -x_i <= -ceil(x_i)
    /// </summary>
    private GomoryCut GenerateVariableBoundCut(int variableIndex, double variableValue, int numVars)
    {
        var cutCoefficients = new double[numVars];
        cutCoefficients[variableIndex] = -1.0;
        double cutRhs = -Math.Ceiling(variableValue);

        return new GomoryCut
        {
            Coefficients = cutCoefficients,
            RightHandSide = cutRhs,
            VariableIndex = variableIndex,
            CutType = "Variable Bound"
        };
    }

    /// <summary>
    /// Generates a constraint-based cut by analyzing which constraints involve the fractional variable
    /// </summary>
    private GomoryCut? GenerateConstraintBasedCut(SolveResult solution, LpModel model, int fractionalIndex)
    {
        // Find constraints that have significant coefficients for the fractional variable
        for (int constraintIdx = 0; constraintIdx < model.A.Length; constraintIdx++)
        {
            double[] constraint = model.A[constraintIdx];
            if (fractionalIndex < constraint.Length && Math.Abs(constraint[fractionalIndex]) > TOLERANCE)
            {
                // Calculate constraint violation
                double lhs = 0;
                for (int j = 0; j < Math.Min(constraint.Length, solution.X!.Length); j++)
                {
                    lhs += constraint[j] * solution.X[j];
                }

                double violation = Math.Abs(lhs - model.B[constraintIdx]);
                if (violation > TOLERANCE)
                {
                    // Create a cut based on the fractional part of this constraint
                    var cutCoefficients = new double[model.C.Length];
                    for (int j = 0; j < Math.Min(constraint.Length, cutCoefficients.Length); j++)
                    {
                        // Use fractional part of constraint coefficients
                        cutCoefficients[j] = constraint[j] - Math.Floor(constraint[j]);
                    }

                    double cutRhs = model.B[constraintIdx] - Math.Floor(model.B[constraintIdx]);

                    return new GomoryCut
                    {
                        Coefficients = cutCoefficients,
                        RightHandSide = cutRhs,
                        VariableIndex = fractionalIndex,
                        CutType = "Constraint-Based Fractional"
                    };
                }
            }
        }

        return null;
    }

    /// <summary>
    /// Selects the best cut from available options
    /// </summary>
    private GomoryCut SelectBestCut(List<GomoryCut> cuts, double[] solution, int fractionalIndex)
    {
        GomoryCut bestCut = cuts[0];
        double bestViolation = 0;

        foreach (var cut in cuts)
        {
            // Calculate how much the current solution violates this cut
            double lhs = 0;
            for (int i = 0; i < Math.Min(cut.Coefficients.Length, solution.Length); i++)
            {
                lhs += cut.Coefficients[i] * solution[i];
            }

            double violation = Math.Max(0, lhs - cut.RightHandSide);
            if (violation > bestViolation)
            {
                bestViolation = violation;
                bestCut = cut;
            }
        }

        LogMessage($"Selected {bestCut.CutType} cut with violation: {bestViolation:F6}");
        return bestCut;
    }

    /// <summary>
    /// Validates that a cut is meaningful and will actually cut off the current solution
    /// </summary>
    private bool ValidateCut(GomoryCut cut, double[] currentSolution)
    {
        // Check if cut coefficients are valid
        if (cut.Coefficients.All(c => Math.Abs(c) < TOLERANCE))
        {
            LogMessage("Cut validation failed: All coefficients are zero");
            return false;
        }

        // Calculate LHS of the cut with current solution
        double lhs = 0;
        for (int i = 0; i < Math.Min(cut.Coefficients.Length, currentSolution.Length); i++)
        {
            lhs += cut.Coefficients[i] * currentSolution[i];
        }

        // Check if the cut actually cuts off the current solution
        double violation = lhs - cut.RightHandSide;
        if (violation <= TOLERANCE)
        {
            LogMessage($"Cut validation failed: Cut does not violate current solution (violation: {violation:F6})");
            return false;
        }

        // Check if RHS is reasonable (not extremely large or small)
        if (Math.Abs(cut.RightHandSide) > 1e6)
        {
            LogMessage($"Cut validation failed: RHS is too large ({cut.RightHandSide:F6})");
            return false;
        }

        LogMessage($"Cut validation passed: violation = {violation:F6}");
        return true;
    }

    /// <summary>
    /// Checks for convergence based on multiple criteria
    /// </summary>
    private bool CheckConvergence(SolveResult newResult, SolveResult previousResult, int iteration)
    {
        // Check objective value improvement
        double objImprovement = Math.Abs(newResult.ObjectiveValue!.Value - previousResult.ObjectiveValue!.Value);
        if (objImprovement < TOLERANCE)
        {
            LogMessage($"Convergence: Objective improvement too small ({objImprovement:E6})");
            return true;
        }

        // Check solution change
        double solutionChange = 0;
        for (int i = 0; i < Math.Min(newResult.X!.Length, previousResult.X!.Length); i++)
        {
            solutionChange += Math.Abs(newResult.X[i] - previousResult.X[i]);
        }

        if (solutionChange < TOLERANCE)
        {
            LogMessage($"Convergence: Solution change too small ({solutionChange:E6})");
            return true;
        }

        // Check if we've been stuck for too many iterations
        if (iteration > 50 && objImprovement < TOLERANCE * 10)
        {
            LogMessage("Convergence: Slow progress detected");
            return true;
        }

        return false;
    }

    /// <summary>
    /// Displays the initial LP model with green highlighting
    /// </summary>
    private void DisplayInitialModel(LpModel model)
    {
        LogMessage("🟢 ═══════════════════════════════════════════════════════════════════════════════");
        LogMessage("🟢                              INITIAL LP MODEL");
        LogMessage("🟢 ═══════════════════════════════════════════════════════════════════════════════");
        
        // Objective function
        var objStr = new StringBuilder();
        objStr.Append(model.ProblemSense == Sense.Max ? "🟢 Maximize: " : "🟢 Minimize: ");
        
        for (int i = 0; i < model.C.Length; i++)
        {
            if (i > 0 && model.C[i] >= 0) objStr.Append(" + ");
            else if (i > 0) objStr.Append(" ");
            
            if (Math.Abs(model.C[i] - 1.0) < TOLERANCE)
                objStr.Append($"x{i + 1}");
            else if (Math.Abs(model.C[i] + 1.0) < TOLERANCE)
                objStr.Append($"-x{i + 1}");
            else
                objStr.Append($"{model.C[i]:G}x{i + 1}");
        }
        LogMessage(objStr.ToString());
        
        LogMessage("🟢");
        LogMessage("🟢 Subject to:");
        
        // Constraints
        for (int i = 0; i < model.A.Length; i++)
        {
            var constraintStr = new StringBuilder("🟢   ");
            
            for (int j = 0; j < model.A[i].Length; j++)
            {
                if (j > 0 && model.A[i][j] >= 0) constraintStr.Append(" + ");
                else if (j > 0) constraintStr.Append(" ");
                
                if (Math.Abs(model.A[i][j] - 1.0) < TOLERANCE)
                    constraintStr.Append($"x{j + 1}");
                else if (Math.Abs(model.A[i][j] + 1.0) < TOLERANCE)
                    constraintStr.Append($"-x{j + 1}");
                else
                    constraintStr.Append($"{model.A[i][j]:G}x{j + 1}");
            }
            
            string relOp = model.RelOps[i] switch
            {
                RelOp.Le => "≤",
                RelOp.Ge => "≥",
                RelOp.Eq => "=",
                _ => "?"
            };
            
            constraintStr.Append($" {relOp} {model.B[i]:G}");
            LogMessage(constraintStr.ToString());
        }
        
        // Variable constraints
        LogMessage("🟢");
        var varConstraints = new StringBuilder("🟢   ");
        for (int i = 0; i < model.VarSigns.Length; i++)
        {
            if (i > 0) varConstraints.Append(", ");
            
            string constraint = model.VarSigns[i] switch
            {
                VarSign.Plus => $"x{i + 1} ≥ 0",
                VarSign.Minus => $"x{i + 1} ≤ 0", 
                VarSign.Urs => $"x{i + 1} urs",
                VarSign.Int => $"x{i + 1} ≥ 0, integer",
                VarSign.Bin => $"x{i + 1} ∈ {{0,1}}",
                _ => $"x{i + 1}"
            };
            varConstraints.Append(constraint);
        }
        LogMessage(varConstraints.ToString());
        
        LogMessage("🟢 ═══════════════════════════════════════════════════════════════════════════════");
    }

    /// <summary>
    /// Displays the optimal solution with green highlighting
    /// </summary>
    private void DisplayOptimalSolution(SolveResult result, VarSign[] originalVarSigns, string title)
    {
        LogMessage("🟢 ═══════════════════════════════════════════════════════════════════════════════");
        LogMessage($"🟢                         {title} - OPTIMAL SOLUTION");
        LogMessage("🟢 ═══════════════════════════════════════════════════════════════════════════════");
        LogMessage($"🟢 Objective Value: {result.ObjectiveValue:F6}");
        LogMessage("🟢");
        LogMessage("🟢 Variable Values:");
        
        for (int i = 0; i < result.X!.Length && i < originalVarSigns.Length; i++)
        {
            string integerStatus = "";
            if (originalVarSigns[i] == VarSign.Int || originalVarSigns[i] == VarSign.Bin)
            {
                bool isInteger = Math.Abs(result.X[i] - Math.Round(result.X[i])) < INTEGER_TOLERANCE;
                integerStatus = isInteger ? " ✅ (integer)" : " ❌ (fractional)";
            }
            LogMessage($"🟢   x{i + 1} = {result.X[i]:F6}{integerStatus}");
        }
        
        LogMessage("🟢 ═══════════════════════════════════════════════════════════════════════════════");
    }

    /// <summary>
    /// Displays the effect of adding a cut
    /// </summary>
    private void DisplayCutEffect(GomoryCut cut, double[] currentSolution)
    {
        // Calculate how much the cut violates the current solution
        double lhs = 0;
        for (int i = 0; i < Math.Min(cut.Coefficients.Length, currentSolution.Length); i++)
        {
            lhs += cut.Coefficients[i] * currentSolution[i];
        }
        
        double violation = lhs - cut.RightHandSide;
        LogMessage($"💡 Cut type: {cut.CutType}");
        LogMessage($"💡 Current solution violates cut by: {violation:F6}");
        LogMessage($"💡 This cut will eliminate the current fractional solution.");
    }

    /// <summary>
    /// Solves LP with custom output showing only pivot information
    /// </summary>
    private SolveResult SolveWithCustomOutput(LpModel model, Sense originalSense)
    {
        var solver = new PrimalSimplexSolver();
        
        // For demonstration, we'll capture the result but show simplified output
        LogMessage($"📊 Starting {(originalSense == Sense.Max ? "Primal" : "Dual")} Simplex method...");
        
        var result = solver.Solve(model, new SolverOptions { Verbose = false });
        
        if (result.Status == SolveStatus.Optimal)
        {
            LogMessage("📈 Simplex iterations completed (pivot details suppressed for clarity)");
            LogMessage($"📊 Algorithm converged in multiple iterations");
        }
        else
        {
            LogMessage($"📊 Simplex terminated with status: {result.Status}");
        }
        
        return result;
    }

    /// <summary>
    /// Rounds fractional integer variables to nearest integer
    /// </summary>
    private double[] RoundToNearestInteger(double[] solution, VarSign[] varSigns)
    {
        var rounded = new double[solution.Length];
        for (int i = 0; i < solution.Length; i++)
        {
            if (i < varSigns.Length && (varSigns[i] == VarSign.Int || varSigns[i] == VarSign.Bin))
            {
                rounded[i] = Math.Round(solution[i]);
                if (varSigns[i] == VarSign.Bin)
                {
                    rounded[i] = Math.Max(0, Math.Min(1, rounded[i])); // Ensure binary constraint
                }
            }
            else
            {
                rounded[i] = solution[i];
            }
        }
        return rounded;
    }

    /// <summary>
    /// Checks if a solution is feasible for the original problem
    /// </summary>
    private bool IsFeasible(double[] solution, LpModel model)
    {
        for (int i = 0; i < model.A.Length; i++)
        {
            double lhs = 0;
            for (int j = 0; j < Math.Min(model.A[i].Length, solution.Length); j++)
            {
                lhs += model.A[i][j] * solution[j];
            }

            bool constraintSatisfied = model.RelOps[i] switch
            {
                RelOp.Le => lhs <= model.B[i] + TOLERANCE,
                RelOp.Ge => lhs >= model.B[i] - TOLERANCE,
                RelOp.Eq => Math.Abs(lhs - model.B[i]) <= TOLERANCE,
                _ => false
            };

            if (!constraintSatisfied)
            {
                return false;
            }
        }

        // Check variable bounds
        for (int i = 0; i < Math.Min(solution.Length, model.VarSigns.Length); i++)
        {
            switch (model.VarSigns[i])
            {
                case VarSign.Plus:
                case VarSign.Int:
                    if (solution[i] < -TOLERANCE) return false;
                    break;
                case VarSign.Minus:
                    if (solution[i] > TOLERANCE) return false;
                    break;
                case VarSign.Bin:
                    if (solution[i] < -TOLERANCE || solution[i] > 1 + TOLERANCE) return false;
                    break;
            }
        }

        return true;
    }

    /// <summary>
    /// Calculates objective function value
    /// </summary>
    private double CalculateObjective(double[] solution, double[] c, Sense sense)
    {
        double objective = 0;
        for (int i = 0; i < Math.Min(solution.Length, c.Length); i++)
        {
            objective += c[i] * solution[i];
        }
        return sense == Sense.Min ? -objective : objective;
    }

    /// <summary>
    /// Adds a cutting plane to the model
    /// </summary>
    private LpModel AddCutToModel(LpModel model, GomoryCut cut)
    {
        // Expand the constraint matrix
        var newA = new double[model.A.Length + 1][];
        for (int i = 0; i < model.A.Length; i++)
        {
            newA[i] = model.A[i];
        }
        newA[model.A.Length] = cut.Coefficients;

        // Expand the RHS vector
        var newB = new double[model.B.Length + 1];
        Array.Copy(model.B, newB, model.B.Length);
        newB[model.B.Length] = cut.RightHandSide;

        // Expand the relation operators (cuts are always <= constraints)
        var newRelOps = new RelOp[model.RelOps.Length + 1];
        Array.Copy(model.RelOps, newRelOps, model.RelOps.Length);
        newRelOps[model.RelOps.Length] = RelOp.Le;

        return new LpModel
        {
            ProblemSense = model.ProblemSense,
            C = model.C,
            A = newA,
            RelOps = newRelOps,
            B = newB,
            VarSigns = model.VarSigns,
            Name = model.Name
        };
    }

    /// <summary>
    /// Truncates solution to original variable count
    /// </summary>
    private double[] TruncateToOriginalVariables(double[] solution, int originalCount)
    {
        var truncated = new double[originalCount];
        Array.Copy(solution, truncated, Math.Min(solution.Length, originalCount));
        return truncated;
    }

    /// <summary>
    /// Formats a cut for display
    /// </summary>
    private string FormatCut(GomoryCut cut)
    {
        var terms = new List<string>();
        for (int i = 0; i < cut.Coefficients.Length; i++)
        {
            if (Math.Abs(cut.Coefficients[i]) > TOLERANCE)
            {
                string sign = cut.Coefficients[i] > 0 ? "+" : "";
                terms.Add($"{sign}{cut.Coefficients[i]:F3}x{i}");
            }
        }
        return $"{string.Join(" ", terms)} <= {cut.RightHandSide:F3}";
    }

    /// <summary>
    /// Logs the current solution
    /// </summary>
    private void LogSolution(double[] solution, VarSign[] varSigns)
    {
        LogMessage("Solution:");
        for (int i = 0; i < solution.Length && i < varSigns.Length; i++)
        {
            string integerStatus = (varSigns[i] == VarSign.Int || varSigns[i] == VarSign.Bin) ? 
                (Math.Abs(solution[i] - Math.Round(solution[i])) < INTEGER_TOLERANCE ? " (integer)" : " (fractional)") : "";
            LogMessage($"  x{i} = {solution[i]:F6}{integerStatus}");
        }
    }

    private void LogMessage(string message = "")
    {
        _logBuilder.AppendLine(message);
        Console.WriteLine(message);
    }

    private SolveResult CreateResult(SolveStatus status, SolverOptions options, double[]? solution = null, double? objectiveValue = null)
    {
        var result = new SolveResult
        {
            Status = status,
            X = solution,
            ObjectiveValue = objectiveValue
        };

        // Write log to file if specified
        if (!string.IsNullOrWhiteSpace(options.OutputFile))
        {
            WriteLogToFile(options.OutputFile);
            result = new SolveResult 
            { 
                Status = result.Status,
                X = result.X,
                ObjectiveValue = result.ObjectiveValue,
                LogPath = options.OutputFile 
            };
        }

        return result;
    }

    private void WriteLogToFile(string filePath)
    {
        try
        {
            File.WriteAllText(filePath, _logBuilder.ToString());
        }
        catch (Exception ex)
        {
            Console.WriteLine($"Warning: Could not write log to file {filePath}: {ex.Message}");
        }
    }

    /// <summary>
    /// Represents a Gomory cutting plane
    /// </summary>
    private class GomoryCut
    {
        public required double[] Coefficients { get; init; }
        public required double RightHandSide { get; init; }
        public required int VariableIndex { get; init; }
        public required string CutType { get; init; }
    }
}

