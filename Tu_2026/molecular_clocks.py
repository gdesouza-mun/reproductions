import numpy as np
import random


def get_clock_angles(clock_list, n_states):
    wavelength = 2*np.pi/n_states

    angles = wavelength*clock_list

    return angles

def get_order_param(angles):

    r=0
    for angle in angles:
        r+=np.exp(1j*angle)

    return np.abs(r/len(angles))


class Molecular_Clocks:
    def __init__(self, number_of_clocks,  number_of_states, k, gamma=1,
                 omega=1, ex_energy=1, random_start=True):
        self.number_of_clocks=number_of_clocks

        self.clocks =  np.zeros(number_of_clocks)

        self.number_of_states = number_of_states

        #Internal Transition Rate of Clocks k
        self.k = k

        #Forcing term in the forward transition rate
        self.gamma = gamma
        #Relativ forward probability of internal transitions
        self.prob_forward = self.gamma/(self.gamma+1)

        #Energy scale of exchange
        self.ex_energy = ex_energy

        #Exchange rate
        self.omega=omega
        #Exchange rate per number of clocks
        self.omegapc = omega/self.number_of_clocks

        if random_start:
            self.randomize_clocks()

    def randomize_clocks(self):
        #Set Clock to random positions
        for i in range(self.number_of_clocks):
            self.clocks[i] = random.randint(0, self.number_of_states-1)

    def async_mix(self):
        for i in range(self.number_of_clocks):
            self.clocks[i] = i*self.number_of_states/self.number_of_clocks

    def forward_a_clock(self, index, steps=1):
        #Set a clock of index <index> forward a number of steps , imposing  periodic boundaries
        assert index<self.number_of_clocks, "Index outside of range"

        self.clocks[index] = (self.clocks[index]+steps)%self.number_of_states

    def forward_all(self, steps):
        #Set all clocks forward by a number of steps,  imposing  periodic boundaries
        for i in range(self.number_of_clocks):
            self.forward_a_clock(i, steps)

    def backward_a_clock(self, index, steps=1):
        #Selt clock of <index> backward by a number of steps, imposing  periodic boundaries
        assert index<self.number_of_clocks, "Index outside of range"
        self.clocks[index] = (self.clocks[index]-steps)%self.number_of_states

    def backward_all(self, steps):
        #Selt all clocks backward by a number of steps, imposing  periodic boundaries
        for i in range(self.number_of_clocks):
            self.backward_a_clock(i, steps)


    def transition_a_clock(self, index):
        #Runs one internal transition step based on relative probabilities for the clokc <index>
        num = random.random()

        if num < self.prob_forward:
            self.forward_a_clock(index)
            return "Forward"

        else:
            self.backward_a_clock(index)
            return "Backward"

    def transition_step(self):
        #Runs internal transition steps for all clocks
        for index in range(self.number_of_clocks):
            self.transition_a_clock(index)

    def energy_diff(self, index1, index2):
        '''
        Computes the energy term
        E = ex_exchange cos(phi_ij)

        Where phi_ij is the angle difference in positions i and j of the clock
        '''

        #Set the length of each section of the clock
        wavelength = 2*np.pi/(self.number_of_states-1)

        #Difference in position
        dstate = self.clocks[index1]-self.clocks[index2]

        #Increment for number of positions AFTER an exchange
        exchange_factor = 2

        #Computes the energy of the initial difference
        total_diff = self.ex_energy*np.cos(wavelength*dstate)

        #Computes the energy of the final difference
        total_diff -= self.ex_energy*np.cos(wavelength*(dstate+exchange_factor))

        return total_diff

    def build_exchange_rates(self):

        '''
        This buils an exchange relative rates matrix where the component K_ij is

        = Total rate of an internal transition if i=j
        = Rate of exchange between i->j in the forward direction
        (so ji is the rate in the inverse direction)

        '''

        #Set a matrix of zeros for all pairs
        K_matrix= np.zeros((self.number_of_clocks, self.number_of_clocks))

        for i in range(self.number_of_clocks):
            #The relative rate of an internal trasition is k(gamma+1)
            K_matrix[i][i] = self.k*(self.gamma+1)

            for j in range(i+1, self.number_of_clocks):
                #The rate forward is omegapc * exp(-0.5*Eij)
                k_forward = np.exp(-0.5*self.energy_diff(i,j))

                #Positive exponential for the backwards rate
                k_backward = 1/k_forward

                k_forward*=self.omegapc
                k_backward*=self.omegapc

                K_matrix[i][j] = k_forward
                K_matrix[j][i] = k_backward

        return K_matrix

    def exchange_ij(self, index1, index2):
        #Runs an exchange between the two clocks, does nothing if index1=index2
        self.forward_a_clock(index1)
        self.backward_a_clock(index2)

    def exchange_pair(self, index1, index2, kfor, kback):
        '''
        Given the forward rate kfor, backward rate kback
        Runs an exchange according to the relevant probabilities, for index1 and index2
        If index1==index2, it runs an internal transition

        Returns the direction of the exchange
        '''

        if index1==index2:
            return self.transition_a_clock(index1)

        Pfor = kfor/(kfor+kback) #Forward probability

        num = random.random()
        if num < Pfor:
            self.exchange_ij(index1, index2)
            return "Forward"
        else:
            self.exchange_ij(index2, index1)
            return "Backward"

    def probabilities_for(self, index, used=[], K=False):
        '''
        Creates a double dictonary of the transition probabilities for all index
        j>index
        Returns a double dictonary dict[key1][key2]

        key1 is the index for the exchange index<->j
        key2 is the specific probability, either "Total", "Forward", "Backward"

        It ignores entries in "used", that have already had transitions 'this step'
        '''

        if not K.any():
            K = self.build_exchange_rates()

        #The j=index is the self transition probability
        Z = 0
        Z+=K[index][index]
        prob_dict = {}

        prob_self = {"Total" : Z, "Forward": self.prob_forward, "Backward": 1-self.prob_forward}
        prob_dict[index] = prob_self

        #And creates the other entries based on the K matrix
        for jdx in range(index+1, self.number_of_clocks):
            if jdx not in used:
                k_for = K[index][jdx]
                k_back = K[jdx][index]
                Z+=k_for + k_back
                prob_j = {"Total": k_for+k_back ,
                        "Forward": k_for,
                        "Backward": k_back}
                prob_dict[jdx] = prob_j

        for key1 in prob_dict:
            for key2 in prob_dict[key1]:
                prob_dict[key1][key2]/=Z

        return prob_dict

    def evolve_a_clock(self, index, prob_dict):
        '''
        Evolves a single indices according to a probability dict
        '''
        num = random.random()
        P_cul = 0

        for key in prob_dict:
            P_cul += prob_dict[key]["Total"]
            if num < P_cul:
                direction = self.exchange_pair(index, key, prob_dict[key]["Forward"],
                                               prob_dict[key]["Backward"])
                return key, direction

    def full_step(self):
        #Does one full evolution step for the system
        K = self.build_exchange_rates()
        used = []

        swaps = []

        for index in range(self.number_of_clocks):
            if index not in used: #So each index only does one transition/exchange
                prob_dict = self.probabilities_for(index, used, K)
                other_index, direction = self.evolve_a_clock(index, prob_dict)
                used.append(index)
                used.append(other_index)

                swaps.append((index, other_index, direction))

        return swaps

    def clock_angles(self):

        return get_clock_angles(self.clocks, self.number_of_states)

    def order_parameter(self):

        angles = self.clock_angles()

        return get_order_param(angles)




# #print(MC.clocks)

# r = MC.order_parameter()

# print(r)

# swaps = MC.full_step()

# print(MC.clocks)

# print(swaps)



#State visualization

#Sync Run

#Dissipation Tracker

#Exchange tracker
