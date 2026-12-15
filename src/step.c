#include <stddef.h>
void step(int dim, int length, double alpha, double beta, double gamma, const double *restrict before, double *restrict after) {
    for (int row=0;row<dim;row++) {
        for (int col=0;col<dim;col++) {
            size_t offset=((size_t)row*dim+col)*length;
            const double *same=before+offset-(row?dim*length:0);
            double *dest=after+offset;
            if (row) {
                dest[0]=gamma*same[0]+(col?beta*same[-length]:0);
                for (int index=1;index<length;index++) dest[index]=gamma*same[index]+(col?beta*same[index-length]+alpha*same[index-length-1]:0);
            } else {
                dest[0]=alpha*same[0];
                for (int index=1;index<length;index++) dest[index]=alpha*same[index]+beta*same[index-1]+(col?gamma*same[index-length-1]:0);
            }
        }
    }
}
