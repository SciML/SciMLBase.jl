module SciMLBaseSparseArraysExt

import ArrayInterface
import SciMLBase: _checkinit_algebraic_rows
import SparseArrays: AbstractSparseMatrix, SparseMatrixCSC, nonzeros, nzrange, rowvals

# Check the value storage because the sparse wrapper can advertise fast
# scalar indexing even when its entries are only accessible on a device.
function _checkinit_algebraic_rows(M::AbstractSparseMatrix)
    if applicable(nonzeros, M) && !ArrayInterface.fast_scalar_indexing(nonzeros(M))
        return _checkinit_algebraic_rows(SparseMatrixCSC(M))
    end
    return invoke(_checkinit_algebraic_rows, Tuple{Any}, M)
end

function _checkinit_algebraic_rows(M::SparseMatrixCSC)
    rows = fill(true, size(M, 1))
    has_zero_column = false
    for j in axes(M, 2)
        zero_column = true
        for p in nzrange(M, j)
            if !iszero(nonzeros(M)[p])
                rows[rowvals(M)[p]] = false
                zero_column = false
            end
        end
        has_zero_column |= zero_column
    end
    return has_zero_column && any(rows) ? rows : nothing
end

end
