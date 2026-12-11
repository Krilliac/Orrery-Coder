#ifndef _STUB_MATH_H
#define _STUB_MATH_H
#define M_PI 3.14159265358979323846
#define M_E 2.7182818284590452354
#define HUGE_VAL (__builtin_huge_val())
#define INFINITY (__builtin_inff())
#define NAN (__builtin_nanf(""))
double sin(double); double cos(double); double tan(double); double asin(double); double acos(double);
double atan(double); double atan2(double, double); double sinh(double); double cosh(double); double tanh(double);
double exp(double); double log(double); double log10(double); double log2(double); double pow(double, double);
double sqrt(double); double cbrt(double); double ceil(double); double floor(double); double fabs(double);
double fmod(double, double); double round(double); double trunc(double); double hypot(double, double);
float sinf(float); float cosf(float); float sqrtf(float); float fabsf(float); float powf(float, float);
float floorf(float); float ceilf(float); float expf(float); float logf(float); float atan2f(float, float);
#define isnan(x) __builtin_isnan(x)
#define isinf(x) __builtin_isinf(x)
#endif
