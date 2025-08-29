using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using Solver.Core.Interfaces;
using Solver.Core.Models;
using Solver.Simplex.Common;

namespace Solver.Integer.CuttingPlane;

public sealed class CuttingPlaneSolver : ISolver
{
    public string Name => "Cutting Plane (Gomory)";

    private readonly StringBuilder _logBuilder = new();

    public SolveResult Solve(LpModel model, SolverOptions? options = null)
    {
        options ??= new SolverOptions();
        _logBuilder.Clear();

        try
        {
            Log("=== CUTTING PLANE METHOD (GOMORY FRACTIONAL) ===");
            Log($"Started at: {DateTime.Now:yyyy-MM-dd HH:mm:ss}");
            Log();

            // If there are no integer-restricted variables, just solve the LP and return
            bool hasIntegerVars = model.VarSigns.Take(model.C.Length)
                .Any(v => v == VarSign.Int || v == VarSign.Bin);
            if (!hasIntegerVars)
            {
                Log("No integer/bin variables detected. Solving LP relaxation only.");
                var lpResult = SolveLpRelaxation(model, options);
                return FinalizeResult(lpResult, options);
            }

            // Convert to canonical form and build initial tableau
            var canonical = CanonicalFormConverter.Convert(model);
            Log("Canonical form created.");
            if (options.Verbose)
            {
                Log(canonical.FormattedProblem);
            }

            var tableau = CreateInitialTableau(canonical);
            Log("Initial tableau built.");
            Log(tableau.ToFormattedString(0));

            // Phase A: Solve LP relaxation to optimality (primal simplex)
            Log("Solving LP relaxation (Primal Simplex) ...");
            var primalStatus = PrimalSimplex(tableau, canonical, options);
            if (primalStatus != SolveStatus.Optimal)
            {
                Log($"LP relaxation not solved to optimality. Status: {primalStatus}");
                return FinalizeResult(new SolveResult { Status = primalStatus }, options);
            }

            // Outer loop: add Gomory cuts until integrality
            int cutCount = 0;
            int iteration = 0;
            while (iteration < options.MaxIterations)
            {
                iteration++;
                var (solution, objectiveValue) = tableau.GetBasicSolution();

                // Extract original variables only (same approach as simplex solver)
                var originalSolution = new double[canonical.OriginalVariables];
                Array.Copy(solution, originalSolution, canonical.OriginalVariables);

                // Check integrality (only on integer/bin variables of the original model)
                if (IsIntegral(originalSolution, model.VarSigns))
                {
                    Log("All integer/bin variables are integral. Optimal integer solution found.");
                    var result = new SolveResult
                    {
                        Status = SolveStatus.Optimal,
                        X = originalSolution,
                        ObjectiveValue = objectiveValue,
                        Basis = tableau.Basis,
                        ReducedCosts = tableau.GetReducedCosts(),
                        Duals = tableau.GetDualValues(canonical.OriginalConstraints)
                    };
                    return FinalizeResult(result, options);
                }

                // Select a row to generate a Gomory fractional cut
                int cutRow = SelectGomoryRow(tableau, canonical, model.VarSigns);
                if (cutRow == -1)
                {
                    Log("No suitable fractional row found for Gomory cut. Stopping.");
                    var result = new SolveResult
                    {
                        Status = SolveStatus.Feasible,
                        X = originalSolution,
                        ObjectiveValue = objectiveValue,
                        Basis = tableau.Basis,
                        ReducedCosts = tableau.GetReducedCosts(),
                        Duals = tableau.GetDualValues(canonical.OriginalConstraints)
                    };
                    return FinalizeResult(result, options);
                }

                // Append cut as a new row with new slack variable, then re-optimize via Dual Simplex
                cutCount++;
                Log($"Adding Gomory cut #{cutCount} from row {cutRow + 1} ...");
                tableau = AddGomoryCut(tableau, cutRow, canonical);
                Log("Re-optimizing with Dual Simplex after adding cut ...");
                var dualStatus = DualSimplex(tableau, canonical);
                if (dualStatus == SolveStatus.Infeasible)
                {
                    Log("Problem became infeasible after adding cuts.");
                    return FinalizeResult(new SolveResult { Status = SolveStatus.Infeasible }, options);
                }

                Log("Current tableau after re-optimization:");
                Log(tableau.ToFormattedString(iteration));
            }

            Log($"Reached maximum iterations ({options.MaxIterations}) without integrality.");
            var (finalSol, finalZ) = tableau.GetBasicSolution();
            var finalOriginal = new double[canonical.OriginalVariables];
            Array.Copy(finalSol, finalOriginal, canonical.OriginalVariables);
            return FinalizeResult(new SolveResult
            {
                Status = SolveStatus.Feasible,
                X = finalOriginal,
                ObjectiveValue = finalZ,
                Basis = tableau.Basis,
                ReducedCosts = tableau.GetReducedCosts(),
                Duals = tableau.GetDualValues(canonical.OriginalConstraints)
            }, options);
        }
        catch (Exception ex)
        {
            Log($"ERROR: {ex.Message}");
            return FinalizeResult(new SolveResult { Status = SolveStatus.NotSolved }, options);
        }
    }

    private SolveResult SolveLpRelaxation(LpModel model, SolverOptions options)
    {
        var canonical = CanonicalFormConverter.Convert(model);
        var tableau = CreateInitialTableau(canonical);
        var status = PrimalSimplex(tableau, canonical, options);
        if (status != SolveStatus.Optimal)
        {
            return new SolveResult { Status = status };
        }
        var (solution, objectiveValue) = tableau.GetBasicSolution();
        var original = new double[canonical.OriginalVariables];
        Array.Copy(solution, original, canonical.OriginalVariables);
        return new SolveResult
        {
            Status = SolveStatus.Optimal,
            X = original,
            ObjectiveValue = objectiveValue,
            Basis = tableau.Basis,
            ReducedCosts = tableau.GetReducedCosts(),
            Duals = tableau.GetDualValues(canonical.OriginalConstraints)
        };
    }

    private static SimplexTableau CreateInitialTableau(CanonicalFormConverter.CanonicalForm canonical)
    {
        var rows = canonical.A.GetLength(0);
        var cols = canonical.A.GetLength(1);

        var tableau = new double[rows + 1, cols + 1];

        // Copy A and b
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < cols; j++)
            {
                tableau[i, j] = canonical.A[i, j];
            }
            tableau[i, cols] = canonical.B[i];
        }

        // Objective row
        for (int j = 0; j < cols; j++)
        {
            tableau[rows, j] = canonical.IsMaximization ? -canonical.C[j] : canonical.C[j];
        }
        tableau[rows, cols] = 0.0;

        // Initial basis: identity columns from slack/surplus handling
        var basis = new int[rows];
        for (int i = 0; i < rows; i++)
        {
            basis[i] = -1;
            for (int j = canonical.OriginalVariables; j < cols; j++)
            {
                bool isIdentity = true;
                for (int k = 0; k < rows; k++)
                {
                    double expected = (k == i) ? 1.0 : 0.0;
                    if (Math.Abs(tableau[k, j] - expected) > 1e-10)
                    {
                        isIdentity = false;
                        break;
                    }
                }
                if (isIdentity)
                {
                    basis[i] = j;
                    break;
                }
            }
        }

        return new SimplexTableau(tableau, basis, canonical.VariableNames, canonical.IsMaximization);
    }

    private SolveStatus PrimalSimplex(SimplexTableau tableau, CanonicalFormConverter.CanonicalForm canonical, SolverOptions options)
    {
        int iter = 0;
        while (iter < options.MaxIterations)
        {
            if (tableau.IsOptimal())
            {
                Log("LP relaxation optimal.");
                return SolveStatus.Optimal;
            }

            int enteringCol = tableau.FindEnteringVariable();
            if (enteringCol == -1)
            {
                Log("Could not find entering variable.");
                return SolveStatus.NotSolved;
            }

            if (tableau.IsUnbounded(enteringCol))
            {
                Log("LP relaxation is unbounded.");
                return SolveStatus.Unbounded;
            }

            int leavingRow = tableau.FindLeavingVariable(enteringCol);
            if (leavingRow == -1)
            {
                Log("Ratio test failed. Problem appears unbounded.");
                return SolveStatus.Unbounded;
            }

            tableau.Pivot(leavingRow, enteringCol);
            iter++;
        }
        Log($"Reached maximum simplex iterations ({options.MaxIterations}).");
        return SolveStatus.NotSolved;
    }

    private static double FractionalPart(double value)
    {
        // Works for positive and negative values
        double floor = Math.Floor(value);
        double frac = value - floor;
        // Normalize very small values
        if (Math.Abs(frac) < 1e-12) return 0.0;
        return frac;
    }

    private static bool IsInteger(double value, double tol = 1e-7)
    {
        return Math.Abs(value - Math.Round(value)) <= tol;
    }

    private static bool IsIntegral(double[] originalSolution, VarSign[] varSigns)
    {
        int n = Math.Min(originalSolution.Length, varSigns.Length);
        for (int i = 0; i < n; i++)
        {
            if (varSigns[i] == VarSign.Int || varSigns[i] == VarSign.Bin)
            {
                if (!IsInteger(originalSolution[i])) return false;
                if (varSigns[i] == VarSign.Bin)
                {
                    if (originalSolution[i] < -1e-7 || originalSolution[i] > 1.0 + 1e-7) return false;
                }
            }
        }
        return true;
    }

    private int SelectGomoryRow(SimplexTableau tableau, CanonicalFormConverter.CanonicalForm canonical, VarSign[] varSigns)
    {
        int bestRow = -1;
        double bestFrac = 0.0;
        var rhs = tableau.RhsColumn;
        var basis = tableau.Basis;
        int constraintRows = tableau.Rows - 1; // Exclude objective

        for (int i = 0; i < constraintRows; i++)
        {
            double b = rhs[i];
            double frac = FractionalPart(b);
            if (frac <= 1e-7) continue; // Not fractional

            int basisVar = (i < basis.Length) ? basis[i] : -1;
            bool basisIsIntegerOriginal = basisVar >= 0 && basisVar < canonical.OriginalVariables
                && (varSigns[basisVar] == VarSign.Int || varSigns[basisVar] == VarSign.Bin);

            // Prefer rows whose basic variable corresponds to an integer original variable
            double score = frac + (basisIsIntegerOriginal ? 0.5 : 0.0);
            if (score > bestFrac)
            {
                bestFrac = score;
                bestRow = i;
            }
        }

        return bestRow;
    }

    private SimplexTableau AddGomoryCut(SimplexTableau tableau, int rowIndex, CanonicalFormConverter.CanonicalForm canonical)
    {
        int oldRows = tableau.Rows;
        int oldCols = tableau.Cols; // includes RHS column
        int vars = oldCols - 1;     // number of variable columns

        // New tableau will have one extra variable (cut slack) and one extra row
        int newRows = oldRows + 1;
        int newCols = oldCols + 1; // extra column inserted before RHS

        var newTab = new double[newRows, newCols];

        // Copy existing rows/cols into new matrix (shift RHS one to the right)
        for (int i = 0; i < oldRows; i++)
        {
            for (int j = 0; j < vars; j++)
            {
                newTab[i, j] = tableau[i, j];
            }
            // New cut variable coefficient initially 0 in existing rows
            newTab[i, vars] = 0.0;
            // RHS moves to last column
            newTab[i, newCols - 1] = tableau[i, oldCols - 1];
        }

        // Build new row coefficients from Gomory fractional cut of selected row
        // Using row form: x_B + sum_j A[i,j] x_j = b  => with bar a_j = -A[i,j]
        // Inequality: sum_j frac(bar a_j) x_j >= frac(b)
        // Add as: -sum_j frac(bar a_j) x_j + s_cut = -frac(b)
        double b = tableau[rowIndex, oldCols - 1];
        double fb = FractionalPart(b);

        for (int j = 0; j < vars; j++)
        {
            double aij = tableau[rowIndex, j];
            double bar = -aij;
            double f = FractionalPart(bar);
            newTab[newRows - 1, j] = -f; // negative fractional part
        }

        // New slack variable for the cut
        newTab[newRows - 1, vars] = 1.0;
        // RHS for the cut row
        newTab[newRows - 1, newCols - 1] = -fb;

        // Update basis: keep old basis, add new cut slack as basic for the new row
        var newBasis = new int[oldRows];
        var oldBasis = tableau.Basis;
        for (int i = 0; i < oldRows - 1; i++)
            newBasis[i] = oldBasis[i];
        newBasis[oldRows - 1] = vars; // index of new cut variable

        // Extend variable names
        var newVarNames = new string[(canonical.VariableNames.Length) + (newCols - (vars + 1)) + (1)];
        // The expression above is clumsy; simpler: build from current tableau variables
        var currentVars = tableau.Variables;
        var finalVarNames = new string[currentVars.Length + 1];
        Array.Copy(currentVars, finalVarNames, currentVars.Length);
        finalVarNames[finalVarNames.Length - 1] = $"g{Guid.NewGuid().ToString()[..4]}"; // unique-ish name

        return new SimplexTableau(newTab, newBasis, finalVarNames, canonical.IsMaximization);
    }

    private SolveStatus DualSimplex(SimplexTableau tableau, CanonicalFormConverter.CanonicalForm canonical)
    {
        // Dual simplex to restore feasibility while maintaining optimality
        // Assumes objective row is already optimal for current basis
        const double eps = 1e-10;
        int safety = 0;
        while (safety < 10000)
        {
            safety++;
            // Find a row with negative RHS
            int leavingRow = -1;
            double mostNegative = -eps;
            for (int i = 0; i < tableau.Rows - 1; i++)
            {
                double rhs = tableau[i, tableau.Cols - 1];
                if (rhs < mostNegative)
                {
                    mostNegative = rhs;
                    leavingRow = i;
                }
            }

            if (leavingRow == -1)
            {
                // All RHS non-negative: feasible
                return SolveStatus.Optimal;
            }

            // Choose entering column using dual ratio test
            int enteringCol = -1;
            double minRatio = double.PositiveInfinity;
            var objRow = tableau.ObjectiveRow; // includes RHS at last position

            for (int j = 0; j < tableau.Cols - 1; j++)
            {
                double a = tableau[leavingRow, j];
                if (a < -eps)
                {
                    double rc = canonical.IsMaximization ? objRow[j] : -objRow[j];
                    double ratio = rc / (-a);
                    if (ratio < minRatio - 1e-12 || (Math.Abs(ratio - minRatio) <= 1e-12 && rc < (canonical.IsMaximization ? 0 : 0)))
                    {
                        minRatio = ratio;
                        enteringCol = j;
                    }
                }
            }

            if (enteringCol == -1)
            {
                // No valid entering column -> infeasible
                return SolveStatus.Infeasible;
            }

            tableau.Pivot(leavingRow, enteringCol);
        }

        return SolveStatus.NotSolved;
    }

    private SolveResult FinalizeResult(SolveResult result, SolverOptions options)
    {
        if (!string.IsNullOrWhiteSpace(options.OutputFile))
        {
            try
            {
                var directory = Path.GetDirectoryName(options.OutputFile);
                if (!string.IsNullOrEmpty(directory) && !Directory.Exists(directory))
                    Directory.CreateDirectory(directory);
                File.WriteAllText(options.OutputFile, _logBuilder.ToString());
                return new SolveResult
                {
                    Status = result.Status,
                    X = result.X,
                    ObjectiveValue = result.ObjectiveValue,
                    Basis = result.Basis,
                    ReducedCosts = result.ReducedCosts,
                    Duals = result.Duals,
                    LogPath = options.OutputFile
                };
            }
            catch (Exception ex)
            {
                // Fallback to returning original result if writing fails
                Log($"Warning: Could not write log to {options.OutputFile}: {ex.Message}");
            }
        }
        return result;
    }

    private void Log(string message = "")
    {
        _logBuilder.AppendLine(message);
        Console.WriteLine(message);
    }
}

