class CnnNpy(keras.Model):
    """
    CNN taking the SNP alignment as input: haplotypes (rows, in population order, with
    sampling_dict[pop] rows for each population) x sites (columns; 0/1 minor-allele coding,
    -1 for missing data or padding). Every haplotype goes through the same convolutions along
    the sites; the results are then averaged over the haplotypes of each population, so the
    order of the haplotypes within a population doesn't matter. The populations' averages are
    combined site by site, convolved again along the sites, and averaged over the sites.
    """
    def __init__(self, n_sites: int, sampling_dict: Dict[str,int], n_classes: int, name=None,
                 **kwargs):
        super().__init__(name=name, **kwargs)
        self.n_sites = n_sites
        self.sampling_dict = dict(sampling_dict)
        self.n_classes = n_classes
        self.population_sizes = [int(size) for size in self.sampling_dict.values()]
        # (1, k) kernels: along the sites of one haplotype, the same weights for every haplotype;
        # "same" padding, so any number of sites works
        self.conv1 = keras.layers.Conv2D(16, (1, 8), strides=(1, 4), padding="same", activation="relu")
        self.conv2 = keras.layers.Conv2D(16, (1, 5), strides=(1, 2), padding="same", activation="relu")
        self.conv3 = keras.layers.Conv1D(64, 5, strides=2, padding="same", activation="relu")
        self.globalpool = keras.layers.GlobalAveragePooling1D()
        self.dense1 = keras.layers.Dense(64, activation='relu')
        self.drop = keras.layers.Dropout(0.2)
        self.dense2 = keras.layers.Dense(n_classes, activation="softmax")

    def call(self, x, return_intermediate=False):
        x = tf.expand_dims(tf.cast(x, tf.float32), axis=-1)   # (batch, haplotypes, sites, 1): 0/1 alleles, -1 missing
        out = self.conv1(x)
        out = self.conv2(out)
        populations = tf.split(out, self.population_sizes, axis=1)
        out = tf.concat([tf.reduce_mean(p, axis=1) for p in populations], axis=-1)
        out = self.conv3(out)
        out = self.globalpool(out)
        out = self.dense1(out)
        out = self.drop(out)
        if return_intermediate:
            return out  # Return feature map before further processing
        return self.dense2(out)