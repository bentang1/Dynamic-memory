/* Program that transforms a given initial two-dimensional matrix into a target
  matrix by applying a sequence of matrix manipulations.

  Skeleton program written by Artem Polyvyanyy, http://polyvyanyy.com/,
  September 2025, with the intention that it be modified by students
  to add functionality, as required by the assignment specification.
  All included code is (c) Copyright University of Melbourne, 2025.

  Authorship Declaration:

  (1) I certify that except for the code provided in the initial skeleton file,
  the program contained in this submission is completely my own individual
  work, except where explicitly noted by further comments that provide details
  otherwise. I understand that work that has been developed by another student,
  or by me in collaboration with other students, or by non-students as a result
  of request, solicitation, or payment, may not be submitted for assessment in
  this subject. I understand that submitting for assessment work developed by
  or in collaboration with other students or non-students constitutes Academic
  Misconduct, and may be penalized by mark deductions, or by other penalties
  determined via the University of Melbourne Academic Honesty Policy, as
  described at https://academicintegrity.unimelb.edu.au.

  (2) I also certify that I have not provided a copy of this work in either
  softcopy or hardcopy or any other form to any other student, and nor will I
  do so until after the marks are released. I understand that providing my work
  to other students, regardless of my intention or any undertakings made to me
  by that other student, is also Academic Misconduct.

  (3) I further understand that providing a copy of the assignment specification
  to any form of code authoring or assignment tutoring service, or drawing the
  attention of others to such services and code that may have been made
  available via such a service, may be regarded as Student General Misconduct
  (interfering with the teaching activities of the University and/or inciting
  others to commit Academic Misconduct). I understand that an allegation of
  Student General Misconduct may arise regardless of whether or not I personally
  make use of such solutions or sought benefit from such actions.

  Signed by: Arthur Tang
  Dated:     14 October 2025
*/

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* #DEFINE'S -----------------------------------------------------------------*/
#define SDELIM "==STAGE %d============================\n" // stage delimiter
#define THEEND "==THE END============================\n"  // end message
#define DIVIDER "-------------------------------------\n" // divider
#define MTXDIM "%dx%d\n"                      // matrix dimensions input format
#define MAX_LINE 100
#define MAX_CMD 4
#define PLUSNNZ 1
#define MINUSNNZ -1

/* TYPE DEFINITIONS ----------------------------------------------------------*/
// Compressed Sparse Row (CSR) matrix representation
typedef struct {
    int rows;  // number of rows in this matrix
    int cols;  // number of columns in this matrix
    int nnz;   // number of stored non-zeros values in this matrix
    int cap;   // matrix capacity to hold non-zero values
    int* vals; // non-zero values in this matrix
    int* cidx; // column indices of non-zero values, in row-major order
    int* rptr; // row pointers
} CSRMatrix_t;

// stores the important information for every row
typedef struct {
    int row;
    int start;
    int end;
    int len;
} CSRRowRange_t;

// the way how each instruction is stores
typedef struct {
    char cmd;          // the command
    int args[MAX_CMD]; // the values after the command
} Instruction_t;

// list of the instrucions read
typedef struct {
    Instruction_t* data;
    int size;
    int cap;
} InstructionList_t;

/* FUNCTION PROTOTYPES -------------------------------------------------------*/

// MAINSTAGES
void stage0(CSRMatrix_t* A, CSRMatrix_t* B, int rows, int cols);
void stage1(CSRMatrix_t* M, CSRMatrix_t* target,
            InstructionList_t* list, int* start_idx, int *steps);
void stage2(CSRMatrix_t* M, CSRMatrix_t* target,
            InstructionList_t* list, int start_idx, int *steps);

//  MATRIX CREATION / MANAGEMENT
CSRMatrix_t* csr_matrix_create(int, int); // create empty CSR matrix
void csr_matrix_free(CSRMatrix_t*);       // free input CSR matrix
void ensure_capacity(CSRMatrix_t* M);
void increment_rptr_row(CSRMatrix_t* M, int r, int delta);
CSRRowRange_t get_row_range(CSRMatrix_t* M, int r);

// MATRIX INPUT / OUTPUT
void process_matrix(CSRMatrix_t* M);
void read_input(CSRMatrix_t* M);
void print_matrix(CSRMatrix_t* M);
void sort_matrix(CSRMatrix_t* M);
void debug_matrix(CSRMatrix_t* M);

// INSTRUCITON HANDLING
void init_instruction_list(InstructionList_t* list);
void append_instruction(InstructionList_t* list, Instruction_t inst);
void handle_instruction(CSRMatrix_t* M, Instruction_t inst);
void read_all_instruction(InstructionList_t* list, int* steps);
void print_instruction(Instruction_t inst);
void free_instruction_list(InstructionList_t* list);

// MATRIX MODIFICATION (STAGE 1)
void set_value(CSRMatrix_t* M, int r, int c, int v);
void swap_value(CSRMatrix_t* M, int r1, int c1, int r2, int c2);
void multiply_all(CSRMatrix_t* M, int v);
void add_all(CSRMatrix_t* M, int v);

// MATRIX MODIFICATION (STAGE 2)
void copy_values_rows(CSRMatrix_t* M, int r1, int r2);
void copy_values_cols(CSRMatrix_t* M, int c1, int c2);
void swap_value_rows(CSRMatrix_t* M, int row1, int row2);
void swap_value_cols(CSRMatrix_t* M, int col1, int col2);

// HELPER FUNCTIONS
int find_index_in_row(CSRMatrix_t* M, int r, int c);
void execute_and_print(CSRMatrix_t* M, CSRMatrix_t* target,
                        Instruction_t inst, int* steps);
void remove_zeros(CSRMatrix_t* M);

/* WHERE IT ALL HAPPENS ----------------------------------------------------*/
int main(void) {

    // initialising the variables and the current & target matrices
    int stage = 0, steps = 0, start_idx, rows, cols;
    assert(scanf(MTXDIM, &rows, &cols) == 2); // assert matrix dimensions
    // create initial matrix of 0s
    CSRMatrix_t* A = csr_matrix_create(rows, cols);
    // create target matrix of 0s
    CSRMatrix_t* B = csr_matrix_create(rows, cols);
    InstructionList_t instrs;

    printf(SDELIM, stage++); // print Stage 0 header
    stage0(A, B, rows, cols);

    init_instruction_list(&instrs);
    read_all_instruction(&instrs, &steps);

    printf(SDELIM, stage++); // print Stage 1 header
    stage1(A, B, &instrs, &start_idx, &steps);

    printf(SDELIM, stage++); // print Stage 2 header
    stage2(A, B, &instrs, start_idx, &steps);

    printf(DIVIDER);
    printf("TA-DAA!!! SOLVED IN %d STEP(S)!\n", steps);
    printf(THEEND);     // print "THE END" message
    csr_matrix_free(A); // free initial matrix
    csr_matrix_free(B); // free target matrix
    free_instruction_list(&instrs);
    return EXIT_SUCCESS; // algorithms are fun!!!
}

//+++++++++++++++++++++++++++++++++++++++++++++++++++++++++ FUNCTIONS:
//============================================== MAINSTAGES
void stage0(CSRMatrix_t* A, CSRMatrix_t* B, int rows, int cols) {

    // where it starts modifying the initial inputs into matrices
    process_matrix(A);
    process_matrix(B);

    // the printing of the matrices
    printf("Initial matrix: %dx%d, nnz=%d\n", rows, cols, A->nnz);
    print_matrix(A);
    printf(DIVIDER);
    printf("Target matrix: %dx%d, nnz=%d\n", rows, cols, B->nnz);
    print_matrix(B);
}

// a helper funciton of everything in stage 1
void stage1(CSRMatrix_t* M, CSRMatrix_t* target,
            InstructionList_t* list, int* start_idx, int *steps) {
    // loops through all the instrucitons
    for (int i = 0; i < list->size; i++) {
        Instruction_t inst = list->data[i];
        

        // returns/exits if it reads a command in stage 2
        if (strchr("sSma", inst.cmd) == NULL) {
            *start_idx = i; // sets the starting index for stage 2
                            // so stage 2 doesnt repeat stage 1
            return;
        }

        execute_and_print(M, target, inst, steps);
    }
    *start_idx = list->size;
}

void stage2(CSRMatrix_t* M, CSRMatrix_t* target,
            InstructionList_t* list, int start_idx, int *steps) {
    for (int i = start_idx; i < list->size; i++) {
        Instruction_t inst = list->data[i];

        execute_and_print(M, target, inst, steps);
    }
}

//============================================== MATRIX CREATION / MANAGEMENT
// Create an empty CSR  matrix of nrows rows and ncols columns
CSRMatrix_t* csr_matrix_create(int nrows, int ncols) {
    assert(nrows >= 0 && ncols >= 0); // check matrix dimensions
    // allocate memory for this matrix
    CSRMatrix_t* A = (CSRMatrix_t*)malloc(sizeof(CSRMatrix_t));
    assert(A != NULL); // check if memory was allocated
    A->rows = nrows;   // set number of rows in the matrix
    A->cols = ncols;   // set number of columns in the matrix
    A->nnz = 0;        // initialize with no non-zero values
    A->cap = 0;        // initialize capacity to no non-zero values
    A->vals = NULL;    // no values to store...
    A->cidx = NULL;    // so there is no need to store column indices
    // allocate array to store row pointers
    A->rptr = (int*)malloc((size_t)(A->rows + 1) * sizeof(int));
    assert(A->rptr != NULL);
    for (int i = 0; i <= A->rows; i++) { // no values, so initialize ...
        A->rptr[i] = 0;                  // ... all row pointers to zeros
    }
    return A;
}

// Free input CSR matrix
void csr_matrix_free(CSRMatrix_t* A) {
    assert(A != NULL);
    free(A->vals); // free matrix values
    free(A->cidx); // free column indices
    free(A->rptr); // free row pointers
    free(A);       // free matrix
}

// helper funiton to ensure capactiy
// if not enough, it reallocates more memory
void ensure_capacity(CSRMatrix_t* M) {
    if (M->nnz + 1 > M->cap) {
        int new_cap = (M->cap == 0 ? 4 : 2 * M->cap);

        // if either realloc fails, abort 
        int* new_vals = realloc(M->vals, (size_t)new_cap * sizeof(int));
        assert(new_vals != NULL);
        
        int* new_cidx = realloc(M->cidx, (size_t)new_cap * sizeof(int));
        assert(new_cidx != NULL);

        M->vals = new_vals;
        M->cidx = new_cidx;
        M->cap = new_cap;
    }
}

// a helper funciton that updates the rptr list
void increment_rptr_row(CSRMatrix_t* M, int r, int delta) {
    for (int i = r + 1; i <= M->rows; i++) {
        M->rptr[i] += delta; // delta can be -1 or +1 depending on
                             // adding or removing an nnz
    }
}

// helper funciton that computs the important information for each row
CSRRowRange_t get_row_range(CSRMatrix_t* M, int r) {
    CSRRowRange_t R;
    R.row = r;
    R.start = M->rptr[r];
    R.end = M->rptr[r + 1];
    R.len = R.end - R.start;
    return R;
}

//============================================== MATRIX INPUT / OUTPUT
// A helper funciton that reads the input and process it
void process_matrix(CSRMatrix_t* M) {
    read_input(M);
    sort_matrix(M);
}

// reading each line of the input until "#"
// each input is then read into a format to set the
// values of corresponding row and columns
void read_input(CSRMatrix_t* M) {

    char line[MAX_LINE]; // needs define
    int r, c, v;

    while (scanf("%s", line) == 1) {
        if (line[0] == '#') {
            break;
        }
        if (sscanf(line, "%d,%d,%d", &r, &c, &v) == 3) {
            set_value(M, r, c, v);
        }
    }
}

// prints out the matrix by looping through the rptr, giving the
// index of the nnz to print out the value at the right location
void print_matrix(CSRMatrix_t* M) {

    // determines the matrix type: big or small
    int is_small_matrix = (M->rows <= 35 && M->cols <= 35);

    for (int r = 0; r < M->rows && is_small_matrix; r++) {
        CSRRowRange_t row = get_row_range(M, r);
        for (int pos = row.start; pos < row.end; pos++) {
            if (M->vals[pos] < 0 || M->vals[pos] > 9) {
                is_small_matrix = 0;
                break;
            }
        }
    }
    
    if (is_small_matrix) {
        for (int r = 0; r < M->rows; r++) {
            printf("[");
            CSRRowRange_t row = get_row_range(M, r);
            int pos = row.start;
            for (int c = 0; c < M->cols; c++) {
                if (pos < row.end && M->cidx[pos] == c) {
                    printf("%d", M->vals[pos]);
                    pos++;
                } else {
                    printf(" ");
                }
            }
            printf("]\n");
        }
    } else { // if not small matrix, print the coordinates
        for (int r = 0; r < M->rows; r++) {
            CSRRowRange_t row = get_row_range(M, r);
            for (int pos = row.start; pos < row.end; pos++) {
                printf("(%d,%d)=%d\n", r, M->cidx[pos], M->vals[pos]);
            }
        }
    }
}

// insertion sort was used to sort the values within each row
void sort_matrix(CSRMatrix_t* M) {
    for (int r = 0; r < M->rows; r++) {
        CSRRowRange_t row = get_row_range(M, r);

        for (int i = row.start + 1; i < row.end; i++) {
            int key_c = M->cidx[i];
            int key_v = M->vals[i];
            int j = i - 1;
            while (j >= row.start && M->cidx[j] > key_c) {
                M->cidx[j + 1] = M->cidx[j];
                M->vals[j + 1] = M->vals[j];
                j--;
            }
            M->cidx[j + 1] = key_c;
            M->vals[j + 1] = key_v;
        }
    }
}

// A helper function that was used to help debug if input was correctly read
// and if the instrucitons was correctly applied to the funciton
// prints out all rptr, cidx, vals array
void debug_matrix(CSRMatrix_t* M) {
    printf("nnz=%d, rows=%d, cols=%d\n", M->nnz, M->rows, M->cols);
    printf("rptr: ");
    for (int i = 0; i <= M->rows; i++) {
        printf("%d ", M->rptr[i]);
    }
    printf("\nvals: ");
    for (int i = 0; i < M->nnz; i++) {
        printf("%d ", M->vals[i]);
    }
    printf("\ncidx: ");
    for (int i = 0; i < M->nnz; i++) {
        printf("%d ", M->cidx[i]);
    }
    printf("\n");
}
//============================================== INSTRUCITON HANDLING
// itialises the list to zero
void init_instruction_list(InstructionList_t* list) {
    list->data = NULL;
    list->size = 0;
    list->cap = 0;
}

// appends the instructions to the list of instructions
// this uses dynamic memory
void append_instruction(InstructionList_t* list, Instruction_t inst) {
    if (list->size >= list->cap) {
        list->cap = (list->cap == 0) ? 8 : list->cap * 2;
        list->data = realloc(list->data, list->cap * sizeof(Instruction_t));
        assert(list->data != NULL);
    }
    list->data[list->size++] = inst;
}

// it reads all the instruction inputs
// it then categlorises what type of instruction it read and
// stores the corresponding values
void read_all_instruction(InstructionList_t* list, int* steps) {
    char line[MAX_LINE];
    // it reads every instruciton line, then compare it to find
    // the correct format
    while (scanf("%s", line) == 1) {
        if (line[0] == '#') {
            break;
        }

        Instruction_t inst = {0};
        inst.cmd = line[0];

        if (inst.cmd == 's') {
            sscanf(line + 2, "%d,%d,%d", &inst.args[0],
                   &inst.args[1], &inst.args[2]);
        } else if (inst.cmd == 'S') {
            sscanf(line + 2, "%d,%d,%d,%d", &inst.args[0], &inst.args[1],
                   &inst.args[2], &inst.args[3]);
        } else if (inst.cmd == 'm' || inst.cmd == 'a') {
            sscanf(line + 2, "%d", &inst.args[0]);
        } else if (inst.cmd == 'r' || inst.cmd == 'c' ||
                   inst.cmd == 'R' || inst.cmd == 'C') {
            sscanf(line + 2, "%d,%d", &inst.args[0], &inst.args[1]);

        }

        //(*steps)++; // the amount of instructions determines the steps
        append_instruction(list, inst);
    }
}

// helper funciton to print the instrucion type and values
void print_instruction(Instruction_t inst) {
    printf("INSTRUCTION %c", inst.cmd);

    // print arguments depending on cmd type
    if (inst.cmd == 's') {
        printf(":%d,%d,%d", inst.args[0], inst.args[1], inst.args[2]);
    } else if (inst.cmd == 'r' || inst.cmd == 'R' ||
               inst.cmd == 'c' || inst.cmd == 'C') {
        printf(":%d,%d", inst.args[0], inst.args[1]);
    } else if (inst.cmd == 'S') {
        printf(":%d,%d,%d,%d", inst.args[0], inst.args[1],
               inst.args[2], inst.args[3]);
    } else if (inst.cmd == 'm' || inst.cmd == 'a') {
        printf(":%d", inst.args[0]);
    }
    printf("\n");
}

// Free input instructions
void free_instruction_list(InstructionList_t* list) {
    free(list->data);
    list->data = NULL;
    list->size = 0;
    list->cap = 0;
}

// it handles the instructions and executes the instruciton
void handle_instruction(CSRMatrix_t* M, Instruction_t inst) {
    // ===== Stage 1 Operations =====
    if (inst.cmd == 's') {
        set_value(M, inst.args[0], inst.args[1], inst.args[2]);
    } else if (inst.cmd == 'S') {
        swap_value(M, inst.args[0], inst.args[1],
                   inst.args[2], inst.args[3]);
    } else if (inst.cmd == 'm') {
        multiply_all(M, inst.args[0]);
    } else if (inst.cmd == 'a') {
        add_all(M, inst.args[0]);
    }
    // ===== Stage 2 Operations =====
    else if (inst.cmd == 'r') {
        copy_values_rows(M, inst.args[0], inst.args[1]);
    } else if (inst.cmd == 'c') {
        copy_values_cols(M, inst.args[0], inst.args[1]);
    } else if (inst.cmd == 'R') {
        swap_value_rows(M, inst.args[0], inst.args[1]);
    } else if (inst.cmd == 'C') {
        swap_value_cols(M, inst.args[0], inst.args[1]);
    }
}

//============================================== STAGE 1
// this was used in stage 0 also
// sets the value with the correct r, c
// instruciton 1, sets the value
void set_value(CSRMatrix_t* M, int r, int c, int v) {
    assert(M != NULL);
    assert(r >= 0 && r < M->rows);
    assert(c >= 0 && c < M->cols);

    CSRRowRange_t row = get_row_range(M, r);
    int pos_C = row.start;
    while (pos_C < row.end && M->cidx[pos_C] < c) {
        pos_C++;
    }

    // if entry exists
    if (pos_C < row.end && M->cidx[pos_C] == c) {
        if (v == 0) {
            // remove the element
            for (int i = pos_C; i < M->nnz - 1; i++) {
                M->vals[i] = M->vals[i + 1];
                M->cidx[i] = M->cidx[i + 1];
            }
            M->nnz--;
            increment_rptr_row(M, r, -1);
        } else {
            M->vals[pos_C] = v; // update existing
        }
        return;
    }

    // Entry does not exist and v != 0
    if (v != 0) {
        ensure_capacity(M); // only need capacity for new nnz
        for (int i = M->nnz; i > pos_C; i--) {
            M->vals[i] = M->vals[i - 1];
            M->cidx[i] = M->cidx[i - 1];
        }
        M->vals[pos_C] = v;
        M->cidx[pos_C] = c;
        M->nnz++;
        increment_rptr_row(M, r, 1);
    }
}

// instruction 2, swaps the values
// similar to the ...
// another helper funciton?
void swap_value(CSRMatrix_t* M, int r1, int c1, int r2, int c2) {

    // finding the index of v1 and v2
    int idx1 = find_index_in_row(M, r1, c1);
    int idx2 = find_index_in_row(M, r2, c2);

    // stores v1 temporarily
    int temp = (idx1 != -1) ? M->vals[idx1] : 0;
    int val2 = (idx2 != -1) ? M->vals[idx2] : 0;

    // sets the value
    set_value(M, r1, c1, val2);
    set_value(M, r2, c2, temp);
}

// instructin 3, multiply by a value
void multiply_all(CSRMatrix_t* M, int v) {
    for (int idx = 0; idx < M->nnz; idx++) {
        M->vals[idx] *= v; // loops through the entire CSR data
                           // multiply v by value
    }
     remove_zeros(M);
}

// instruction 4, add by a value
void add_all(CSRMatrix_t* M, int v) {
    for (int idx = 0; idx < M->nnz; idx++) {
        M->vals[idx] += v; // loops through the entire CSR data
                           // adds v to the value
    }
     remove_zeros(M);
}

//============================================== STAGE2
// instruction 5, copiues the values from r1 to r2
void copy_values_rows(CSRMatrix_t* M, int r1, int r2) {
    if (r1 == r2) {
        return; // avoid self copy
    }

    // find the index of the nnz in r1, then sets the values to r2
    for (int c = 0; c < M->cols; c++) {
        int idx = find_index_in_row(M, r1, c);
        int val = (idx != -1) ? M->vals[idx] : 0;
        set_value(M, r2, c, val);
    }
}

// instruction 6, copies the values from c1 to c2
void copy_values_cols(CSRMatrix_t* M, int c1, int c2) {
    if (c1 == c2) {
        return; // avoid self copy
    }

    // find the index of nnz in c1, then sets the value to c2
    for (int r = 0; r < M->rows; r++) {
        int idx = find_index_in_row(M, r, c1);
        int val = (idx != -1) ? M->vals[idx] : 0;
        set_value(M, r, c2, val);
    }
}

// instruction 7, swaps the entire row with the destination
void swap_value_rows(CSRMatrix_t* M, int row1, int row2) {
    if (row1 == row2) {
        return; // avoid self swap
    }
    int* temp_vals = malloc(M->cols * sizeof(int));
    assert(temp_vals != NULL);

    // store row1 in temp array, and allocates memory
    for (int c = 0; c < M->cols; c++) {
        int idx = find_index_in_row(M, row1, c);
        temp_vals[c] = (idx != -1) ? M->vals[idx] : 0;
    }

    // copy row2 into row1
    copy_values_rows(M, row2, row1);

    // copy temp into row2
    for (int c = 0; c < M->cols; c++) {
        set_value(M, row2, c, temp_vals[c]);
    }
    free(temp_vals); // frees the allocated memory
}

// instruction 8, swaps the entire column with the destination
void swap_value_cols(CSRMatrix_t* M, int col1, int col2) {
    if (col1 == col2) {
        return; // avoid self swap
    }
    int* temp_vals = malloc(M->rows * sizeof(int));
    assert(temp_vals != NULL);

    // store col1 in temp array
    for (int r = 0; r < M->rows; r++) {
        int idx = find_index_in_row(M, r, col1);
        temp_vals[r] = (idx != -1) ? M->vals[idx] : 0;
    }

    // copy col2 into col1
    copy_values_cols(M, col2, col1);

    // copy temp into col2
    for (int r = 0; r < M->rows; r++) {
        set_value(M, r, col2, temp_vals[r]);
    }

    free(temp_vals);
}

//============================================== HELPER
// performs a binary search in rptr to find the index of
// column c in the CSR structure.
int find_index_in_row(CSRMatrix_t* M, int r, int c) {
    CSRRowRange_t row = get_row_range(M, r);
    int left = row.start, right = row.end - 1;
    while (left <= right) {
        int mid = (left + right) / 2;
        if (M->cidx[mid] == c) return mid;
        if (M->cidx[mid] < c) left = mid + 1;
        else right = mid - 1;
    }
    return -1;
}

// A helper funciton to make the program cleaner
// it handles the instructions then print int he correct format
void execute_and_print(CSRMatrix_t* M, CSRMatrix_t* target,
                        Instruction_t inst, int* steps) {
    handle_instruction(M, inst);
    (*steps)++;
    print_instruction(inst);
    printf("Current matrix: %dx%d, nnz=%d\n", M->rows, M->cols, M->nnz);
    print_matrix(M);

    printf("Target matrix: %dx%d, nnz=%d\n", target->rows,
           target->cols, target->nnz);
    print_matrix(target);
}

// helper function to remove all zero entries
void remove_zeros(CSRMatrix_t* M) {
    for (int r = 0; r < M->rows; r++) {
        CSRRowRange_t row = get_row_range(M, r);
        for (int pos = row.start; pos < row.end; pos++) {
            if (M->vals[pos] == 0) {
                // use set_value to properly remove the zero
                set_value(M, r, M->cidx[pos], 0);
                // adjust pos since we just removed an element
                row = get_row_range(M, r);
                pos--;
            }
        }
    }
}