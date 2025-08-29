using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using Solver.Core.Interfaces;
using Solver.Core.Models;
using Solver.Simplex.Common;

namespace Solver.Integer.CuttingPlane;

public sealed class CuttingPlaneSolver : ISolver
{
    public string Name => "Cutting Plane (Gomory)";

    public SolveResult Solve(LpModel model, SolverOptions? options = null)
    {
        options ??= new SolverOptions();

        // Basic validation
        if (model.C.Length != model.VarSigns.Length)
            return new SolveResult { Status = SolveStatus.NotSolved };

        // We'll iteratively solve LP relaxations and add Gomory fractional cuts
        var currentModel = CloneModel(model);
        int maxCuts = Math.Min(100, Math.Max(10, options.MaxIterations / 10));

        for (int cutIter = 0; cutIter < maxCuts; cutIter++)
        {
            // Solve current LP relaxation using an internal simplex (tableau) so we can access rows for cuts
            var cf = CanonicalFormConverter.Convert(currentModel);

            if (!HasFeasibleInitialSolution(cf))
                return new SolveResult { Status = SolveStatus.Infeasible };

            var tableau = CreateInitialTableau(cf);
            var simplexStatus = SolveTableauToOptimal(tableau, cf, options.MaxIterations);
            if (simplexStatus != SolveStatus.Optimal)
                return new SolveResult { Status = simplexStatus };

            // Extract basic feasible solution
            var (fullSolution, objectiveValue) = tableau.GetBasicSolution();
            var originalVarCount = Math.Min(cf.OriginalVariables, fullSolution.Length);
            var xOriginal = new double[originalVarCount];
            Array.Copy(fullSolution, xOriginal, originalVarCount);

            // Check integrality for integer-constrained variables
            if (IsIntegerFeasible(xOriginal, currentModel.VarSigns))
            {
                return new SolveResult
                {
                    Status = SolveStatus.Optimal,
                    X = xOriginal,
                    ObjectiveValue = objectiveValue,
                    Basis = tableau.Basis,
                    ReducedCosts = tableau.GetReducedCosts(),
                    Duals = tableau.GetDualValues(cf.OriginalConstraints)
                };
            }

            // Not integer feasible: add one Gomory fractional cut
            if (!TryAddGomoryCut(tableau, cf, ref currentModel))
            {
                // Could not generate a useful cut; stop
                return new SolveResult
                {
                    Status = SolveStatus.Feasible,
                    X = xOriginal,
                    ObjectiveValue = objectiveValue
                };
            }
        }

        // Reached cut limit without integrality
        return new SolveResult { Status = SolveStatus.NotSolved };
    }

    private static bool IsIntegerFeasible(double[] x, VarSign[] varSigns)
    {
        const double tol = 1e-7;
        int n = Math.Min(x.Length, varSigns.Length);
        for (int j = 0; j < n; j++)
        {
            if (varSigns[j] == VarSign.Int || varSigns[j] == VarSign.Bin)
            {
                double v = x[j];
                double nearest = Math.Round(v);
                if (Math.Abs(v - nearest) > tol) return false;
                if (varSigns[j] == VarSign.Bin && (nearest < -tol || nearest > 1 + tol)) return false;
            }
        }
        return true;
    }

    private static bool HasFeasibleInitialSolution(CanonicalFormConverter.CanonicalForm canonicalForm)
    {
        // Simplified feasibility check (same as in PrimalSimplexSolver)
        var rows = canonicalForm.A.GetLength(0);
        var cols = canonicalForm.A.GetLength(1);

        for (int i = 0; i < canonicalForm.B.Length; i++)
            if (canonicalForm.B[i] < -1e-10) return false;

        int identityColumns = 0;
        for (int j = canonicalForm.OriginalVariables; j < cols; j++)
        {
            bool isIdentityColumn = false;
            int nonZeroRow = -1;
            for (int i = 0; i < rows; i++)
            {
                if (Math.Abs(canonicalForm.A[i, j] - 1.0) < 1e-10)
                {
                    if (nonZeroRow == -1)
                    {
                        nonZeroRow = i;
                        isIdentityColumn = true;
                    }
                    else
                    {
                        isIdentityColumn = false;
                        break;
                    }
                }
                else if (Math.Abs(canonicalForm.A[i, j]) > 1e-10)
                {
                    isIdentityColumn = false;
                    break;
                }
            }
            if (isIdentityColumn) identityColumns++;
        }
        return identityColumns >= rows;
    }

    private static SimplexTableau CreateInitialTableau(CanonicalFormConverter.CanonicalForm canonicalForm)
    {
        var rows = canonicalForm.A.GetLength(0);
        var cols = canonicalForm.A.GetLength(1);

        var tableau = new double[rows + 1, cols + 1];

        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < cols; j++)
                tableau[i, j] = canonicalForm.A[i, j];
            tableau[i, cols] = canonicalForm.B[i];
        }

        for (int j = 0; j < cols; j++)
            tableau[rows, j] = canonicalForm.IsMaximization ? -canonicalForm.C[j] : canonicalForm.C[j];
        tableau[rows, cols] = 0;

        var basis = new int[rows];
        for (int i = 0; i < rows; i++)
        {
            basis[i] = -1;
            for (int j = canonicalForm.OriginalVariables; j < cols; j++)
            {
                bool isIdentityColumn = true;
                for (int k = 0; k < rows; k++)
                {
                    double expected = (k == i) ? 1.0 : 0.0;
                    if (Math.Abs(tableau[k, j] - expected) > 1e-10)
                    {
                        isIdentityColumn = false;
                        break;
                    }
                }
                if (isIdentityColumn)
                {
                    basis[i] = j;
                    break;
                }
            }
        }

        return new SimplexTableau(tableau, basis, canonicalForm.VariableNames, canonicalForm.IsMaximization);
    }

    private static SolveStatus SolveTableauToOptimal(SimplexTableau tableau, CanonicalFormConverter.CanonicalForm cf, int maxIterations)
    {
        int iter = 0;
        while (iter < maxIterations)
        {
            if (tableau.IsOptimal())
                return SolveStatus.Optimal;

            int enteringCol = tableau.FindEnteringVariable();
            if (enteringCol == -1)
                return SolveStatus.NotSolved;

            if (tableau.IsUnbounded(enteringCol))
                return SolveStatus.Unbounded;

            int leavingRow = tableau.FindLeavingVariable(enteringCol);
            if (leavingRow == -1)
                return SolveStatus.Unbounded;

            tableau.Pivot(leavingRow, enteringCol);
            iter++;
        }
        return SolveStatus.NotSolved;
    }

    private static bool TryAddGomoryCut(SimplexTableau tableau, CanonicalFormConverter.CanonicalForm cf, ref LpModel currentModel)
    {
        int rows = tableau.Rows;
        int cols = tableau.Cols;
        int lastCol = cols - 1;

        // Pick the row with the largest fractional RHS
        int cutRow = -1;
        double bestFrac = 0.0;
        for (int i = 0; i < rows - 1; i++)
        {
            double rhs = tableau[i, lastCol];
            double frac = FractionalPart(rhs);
            if (frac > 1e-8 && frac > bestFrac)
            {
                // Prefer rows whose basic variable is an original variable (not a slack)
                int basisCol = tableau.Basis.Length > i ? tableau.Basis[i] : -1;
                if (basisCol >= 0 && basisCol < cf.OriginalVariables)
                {
                    cutRow = i;
                    bestFrac = frac;
                }
                else if (cutRow == -1)
                {
                    // Fallback if no better candidate yet
                    cutRow = i;
                    bestFrac = frac;
                }
            }
        }

        if (cutRow == -1)
            return false;

        // Build cut coefficients over original decision variables only
        int n = Math.Min(cf.OriginalVariables, currentModel.C.Length);
        var coeffs = new double[n];
        int basisIndex = tableau.Basis.Length > cutRow ? tableau.Basis[cutRow] : -1;

        for (int j = 0; j < n; j++)
        {
            if (j == basisIndex) continue; // skip basic variable
            if (!(currentModel.VarSigns[j] == VarSign.Int || currentModel.VarSigns[j] == VarSign.Bin)) continue; // only integer vars
            double aij = tableau[cutRow, j];
            double fij = FractionalPart(aij);
            if (fij > 1e-10) coeffs[j] = fij;
        }

        double rhsFrac = FractionalPart(tableau[cutRow, lastCol]);

        // If cut is trivial, fail
        if (rhsFrac < 1e-10 || coeffs.All(v => Math.Abs(v) < 1e-12))
            return false;

        // Append cut: sum f(a_ij) x_j >= f(b_i)
        currentModel = AppendConstraint(currentModel, coeffs, RelOp.Ge, rhsFrac);
        return true;
    }

    private static double FractionalPart(double value)
    {
        // f(x) = x - floor(x)
        double f = value - Math.Floor(value + 1e-12);
        // Normalize tiny roundoff
        if (f < 1e-12) f = 0.0;
        if (f > 1 - 1e-12) f = 0.0;
        return f;
    }

    private static LpModel AppendConstraint(LpModel model, double[] coeffs, RelOp relOp, double rhs)
    {
        int m = model.B.Length;
        int n = model.C.Length;

        var newA = new double[m + 1][];
        for (int i = 0; i < m; i++)
        {
            newA[i] = new double[n];
            Array.Copy(model.A[i], newA[i], n);
        }
        newA[m] = new double[n];
        Array.Copy(coeffs, newA[m], Math.Min(n, coeffs.Length));

        var newB = new double[m + 1];
        Array.Copy(model.B, newB, m);
        newB[m] = rhs;

        var newRelOps = new RelOp[m + 1];
        Array.Copy(model.RelOps, newRelOps, m);
        newRelOps[m] = relOp;

        return new LpModel
        {
            ProblemSense = model.ProblemSense,
            C = (double[])model.C.Clone(),
            A = newA,
            RelOps = newRelOps,
            B = newB,
            VarSigns = (VarSign[])model.VarSigns.Clone(),
            Name = model.Name
        };
    }

    private static LpModel CloneModel(LpModel model)
    {
        int m = model.B.Length;
        int n = model.C.Length;
        var Aclone = new double[m][];
        for (int i = 0; i < m; i++)
        {
            Aclone[i] = new double[n];
            Array.Copy(model.A[i], Aclone[i], n);
        }

        return new LpModel
        {
            ProblemSense = model.ProblemSense,
            C = (double[])model.C.Clone(),
            A = Aclone,
            RelOps = (RelOp[])model.RelOps.Clone(),
            B = (double[])model.B.Clone(),
            VarSigns = (VarSign[])model.VarSigns.Clone(),
            Name = model.Name
        };
    }
}

