#ifndef PWNL_HH
#define PWNL_HH

extern "C"{
   #include "softfloat.h"
}


#define PWNL_EXP (0)
#define PWNL_RECIP (1)
#define PWNL_RSQRT (2)
#define PWNL_LN (3)

namespace gem5
{
    namespace RiscvISA
    {
        class Vpwnl
        {
        public:
            /*
             * constructor function
             */
            Vpwnl();

            /*
             * float16/bfloat16 piece-wise non-linear api
             */
            float16_t pwnl(float16_t input, float32_t* parament, int idx);
            bfloat16_t pwnl(bfloat16_t input, float32_t* parament, int idx);

            /*
             * float32 piece-wise non-linear api
             */
            float32_t pwnl(float32_t input, float32_t* parament, int idx);
        };
    } // namespace RiscvISA
} // namespace gem5

#endif
