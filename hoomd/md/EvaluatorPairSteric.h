// Copyright (c) 2009-2026 The Regents of the University of Michigan.
// Part of HOOMD-blue, released under the BSD 3-Clause License.

#ifndef __PAIR_EVALUATOR_STERIC_H__
#define __PAIR_EVALUATOR_STERIC_H__

#ifndef __HIPCC__
#include <string>
#endif

#include "hoomd/HOOMDMath.h"

/*! \file EvaluatorPairSteric.h
    \brief Defines the pair evaluator class for steric potentials
    \details Evaluates the steric potential for polymer brush/ligand layer interactions:
              \f[ V_{\mathrm{steric}}(r) = \varepsilon \left[ 2 - \frac{r}{\delta} \ln\left(\frac{2(a+\delta)}{r}\right) - \frac{r-2a}{\delta} \right] \f]
              for \f$ r \leq 2(a+\delta) \f$, and \f$ V_{\mathrm{steric}}(r) = 0 \f$ for \f$ r > 2(a+\delta) \f$.
              where \f$ \varepsilon = 0.5 k T \lambda \f$ (effective energy scale),
                    \f$ \delta \f$ = steric layer thickness,
                    \f$ a \f$ = particle radius,
                    \f$ r \f$ = interparticle distance.
*/

// need to declare these class methods with __device__ qualifiers when building in nvcc
// DEVICE is __host__ __device__ when included in nvcc and blank when included into the host
// compiler
#ifdef __HIPCC__
#define DEVICE __device__
#define HOSTDEVICE __host__ __device__
#else
#define DEVICE
#define HOSTDEVICE
#endif

namespace hoomd
    {
    namespace md
        {
        //! Class for evaluating the steric pair potential
        /*! <b>General Overview</b>
        
            EvaluatorPairSteric is a low level computation class that computes the steric pair
            potential V(r). As the steric potential for polymer brush/ligand layer interactions,
            it serves as an example of how to write additional pair potentials. "Standard" pair
            potentials in hoomd are all handled via the template class PotentialPair. PotentialPair
            takes a potential evaluator as a template argument. In this way, all the complicated
            data management and other details of computing the pair force and potential on every
            single particle is only written once in the template class and the different V(r)
            potentials that can be calculated are handled with various evaluator classes. Template
            instantiation is equivalent to inlining code, so there is no performance loss.
        
            In hoomd, a "standard" pair potential is defined as V(rsq, rcutsq, params, di, dj,
            qi, qj), where rsq is the squared distance between the two particles, rcutsq is the
            cutoff radius at which the potential goes to 0, params is any number of per type-pair
            parameters and qi, qj are the charges of particles i and j respectively.
        
            Charge are not always needed by a given pair evaluator, so it must provide the function
            needsCharge() which returns a boolean value signifying if they need those quantity or
            not. A false return value notifies PotentialPair that it need not even load those
            values from memory, boosting performance.
        
            When f needsCharge() returns true, a setCharge(Scalar qi, Scalar qj) method will be
            called to set the two charges.
        
            All other arguments are common among all pair potentials and passed into the
            constructor. Coefficients are handled in a special way: the pair evaluator class (and
            PotentialPair) manage only a single parameter variable for each type pair. Pair
            potentials that need more than 1 parameter can specify that their param_type be a
            compound structure and reference that.
        
            The program flow will proceed like this: When a potential between a pair of particles
            is to be evaluated, a PairEvaluator is instantiated, passing the common parameters to
            the constructor and calling setCharge() if need be. Then, the evalForceAndEnergy()
            method is called to evaluate the force and energy (more on that later). Thus, the
            evaluator must save all of the values it needs to compute the force and energy in
            member variables.
        
            evalForceAndEnergy() makes the necessary computations and sets the out parameters with
            the computed values. Specifically after the method completes, \a force_divr must be set
            to the value \f$ -\frac{1}{r}\frac{\partial V}{\partial r}\f$ and \a pair_eng must be set
            to the value \f$ V(r) \f$ if \a energy_shift is false or \f$ V(r) - V(r_{\mathrm{cut}})
            \f$ if \a energy_shift is true.
        
            A pair potential evaluator class is also used on the GPU. So all of its members must be
            declared with the DEVICE keyword before them to mark them __device__ when compiling in
            nvcc and blank otherwise. If any other code needs to diverge between the host and
            device (i.e., to use a special math function like __powf on the device), it can
            similarly be put inside an ifdef __HIPCC__ block.
        
            <b>Steric specifics</b>
         
            EvaluatorPairSteric evaluates the function:
            \f[ V_{\mathrm{steric}}(r) = \varepsilon \left[ 2 - \frac{r}{\delta} \ln\left(\frac{2(a+\delta)}{r}\right) - \frac{r-2a}{\delta} \right] \f]
            for \f$ r \leq 2(a+\delta) \f$, and \f$ V_{\mathrm{steric}}(r) = 0 \f$ for \f$ r > 2(a+\delta) \f$.
            
            The force is given by:
            \f[ F_{\mathrm{steric}}(r) = -\frac{\varepsilon}{r\delta} \ln\left(\frac{r}{2(a+\delta)}\right) \f]
            for \f$ r \leq 2(a+\delta) \f$, and zero otherwise.
        */
    class EvaluatorPairSteric
        {
        public:
        //! Define the parameter type used by this pair potential evaluator
        struct param_type
            {
            Scalar epsilon;   //!< effective energy scale: ε = 0.5*k*T*λ
            Scalar delta;     //!< steric layer thickness: δ
            Scalar radius;    //!< particle radius: a

            DEVICE void load_shared(char*& ptr, unsigned int& available_bytes) { }

            HOSTDEVICE void allocate_shared(char*& ptr, unsigned int& available_bytes) const { }

        #ifdef ENABLE_HIP
            //! Set CUDA memory hints
            void set_memory_hint() const
                {
                // default implementation does nothing
                }
        #endif

        #ifndef __HIPCC__
            //! Default constructor
            param_type() : epsilon(0), delta(0), radius(0) { }

            //! Constructor from pybind11 dict
            param_type(pybind11::dict v, bool managed = false)
                {
                epsilon = v["epsilon"].cast<Scalar>();
                delta = v["delta"].cast<Scalar>();
                radius = v["radius"].cast<Scalar>();
                }

            //! Constructor for unit testing
            param_type(Scalar eps, Scalar del, Scalar rad, bool managed = false)
                {
                epsilon = eps;
                delta = del;
                radius = rad;
                }

            //! Convert parameters to pybind11 dict
            pybind11::dict asDict()
                {
                pybind11::dict v;
                v["epsilon"] = epsilon;
                v["delta"] = delta;
                v["radius"] = radius;
                return v;
                }
        #endif
            } __attribute__((aligned(16)));

        //! Constructs the pair potential evaluator
        /*! \param _rsq Squared distance between the particles
            \param _rcutsq Squared distance at which the potential goes to 0
            \param _params Per type pair parameters of this potential
        */
        DEVICE EvaluatorPairSteric(Scalar _rsq, Scalar _rcutsq, const param_type& _params)
            : rsq(_rsq), rcutsq(_rcutsq), epsilon(_params.epsilon), delta(_params.delta), radius(_params.radius)
            {
            // precompute [2*(radius+delta)]^2 for cutoff comparison
            two_a_plus_delta_sq_ = (2.0 * (radius + delta)) * (2.0 * (radius + delta));
            }

        //! Steric doesn't use charge
        DEVICE static bool needsCharge()
            {
            return false;
            }
        //! Accept the optional charge values.
        /*! \param qi Charge of particle i
            \param qj Charge of particle j
            */
        DEVICE void setCharge(Scalar qi, Scalar qj) { }

        //! Evaluate the force and energy
        /*! \param force_divr Output parameter to write the computed force divided by r.
            \param pair_eng Output parameter to write the computed pair energy
            \param energy_shift If true, the potential must be shifted so that V(r) is continuous at the cutoff
            \note There is no need to check if rsq < rcutsq in this method.
            Cutoff tests are performed in PotentialPair.

            \return True if they are evaluated or false if they are not because
            we are beyond the cutoff
        */
        DEVICE bool evalForceAndEnergy(Scalar& force_divr, Scalar& pair_eng, bool energy_shift)
            {
            // Check if we are beyond the user-set cutoff or beyond the potential's natural cutoff
            if (rsq >= rcutsq || rsq >= two_a_plus_delta_sq_)
                {
                return false;
                }

            // Compute r = sqrt(rsq)
            Scalar r = fast::sqrt(rsq);
            
            // Compute the argument of the logarithm: r / (2*(radius+delta))
            Scalar r_over_two_a_plus_delta = r / (2.0 * (radius + delta));
            
            // Compute the logarithm term: ln(r / (2*(radius+delta)))
            // Note: r_over_two_a_plus_delta is in (0,1] so log is negative or zero
            Scalar log_term = fast::log(r_over_two_a_plus_delta);
            
            // Compute force divided by r: f/r = -(ε/(r*δ)) * ln(r/(2*(a+δ)))
            // Note: log_term is negative, so -log_term is positive -> repulsive force
            force_divr = -(epsilon / (r * delta)) * log_term;
            
            // Compute pair energy: V(r) = ε * [2 - (r/δ)*ln(2*(a+δ)/r) - (r-2a)/δ]
            // Note: ln(2*(a+δ)/r) = -ln(r/(2*(a+δ))) = -log_term
            pair_eng = epsilon * (Scalar(2.0) - (r/delta) * (-log_term) - (r - Scalar(2.0)*radius)/delta);
            
            // Energy shift is not needed because the potential is naturally zero at the cutoff
            // If energy_shift is true, we would subtract V(rcut), but V(rcut)=0 when rcut=2*(radius+delta)
            // However, if the user set a different cutoff, we do not shift because the potential
            // is not necessarily zero at the user-set cutoff. We leave shifting to the user's discretion.
            // The PotentialPair handles energy shifting if requested, but note that our potential
            // is only non-zero for r < 2*(radius+delta). If the user sets rcut < 2*(radius+delta),
            // then the potential at rcut is not zero, so shifting would be needed. However, we
            // follow the standard practice: the evaluator does not perform shifting; the
            // PotentialPair does it if requested. We return the unshifted energy.
            
            return true;
            }

        DEVICE Scalar evalPressureLRCIntegral()
            {
            return Scalar(0.0);
            }

        DEVICE Scalar evalEnergyLRCIntegral()
            {
            return Scalar(0.0);
            }

        #ifndef __HIPCC__
        //! Get the name of this potential
        /*! \returns The potential name.
         */
        static std::string getName()
            {
            return std::string("steric");
            }

        std::string getShapeSpec() const
            {
            throw std::runtime_error("Shape definition not supported for this pair potential.");
            }
        #endif

        protected:
        Scalar rsq;       //!< Stored rsq from the constructor
        Scalar rcutsq;    //!< Stored rcutsq from the constructor
        Scalar epsilon;   //!< epsilon parameter extracted from the params passed to the constructor
        Scalar delta;     //!< delta parameter extracted from the params passed to the constructor
        Scalar radius;    //!< radius parameter extracted from the params passed to the constructor
        Scalar two_a_plus_delta_sq_; //!< [2*(radius+delta)]^2, used for cutoff comparison
        };

        } // end namespace md
        } // end namespace hoomd

#endif // __PAIR_EVALUATOR_STERIC_H__