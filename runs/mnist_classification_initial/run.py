
from jax.typing import ArrayLike

from cweb.model import *
from cweb.states import *
from cweb.utils import *
from cweb.data import *
from cweb.optimisation import *
from cweb.helpers import random_phases
from cweb.sample import apply_unitary_and_measure

import math
import jax
import jax.numpy as jnp
import pandas as pd
import os
import pathlib

LABEL      = 'label'
EPOCH      = 'epoch'
TRAIN_LOSS = 'train_loss'
TRAIN_ACC  = 'train_acc'
TEST_LOSS  = 'test_loss'
TEST_ACC   = 'test_acc'

def initialise_model(
        key : ArrayLike, 
        m : int, 
        n : int, 
        data_dim : int, 
        n_classes : int
    ) -> tuple[ReuploadingClements,AffineLayer]:
    """
    Initialises the model using a random key.

    Args:
        key (ArrayLike) : The random key used to generate parameters.
        m (int)         : The number of photonice modes.
        n (int)         : The number of photons input.
        data_dim (int)  : The dimension of the input data.
        n_classes (int) : The number of output classes.

    Returns:
        tuple[ReuploadingClements,AffineLayer] : A pytree (in this can tuple of dataclasses) representing the model.
    """

    # The first column reuploads the remaining are  parameterised
    columns = [ReuploadingClementsColumn(data_dim, jnp.arange(m), is_primary=True)]
    for i in range(1, m):
        key, subkey = jax.random.split(key)
        is_primary = (i % 2) == 0
        columns.append(ClementsColumn(random_phases(subkey, m), is_primary=is_primary))

    key, subkey = jax.random.split(key)
    rc = ReuploadingClements(
        diagonal_phases=random_phases(jax.random.fold_in(subkey, 0), m),
        columns=columns,
        data_dim=data_dim
    )

    # Generate affine transformation for final layer
    n_fock_states = math.comb(n + m - 1, n)

    key, subkey = jax.random.split(key)
    weights = jax.random.normal(subkey, (n_classes, n_fock_states))

    key, subkey = jax.random.split(key)
    biases = jax.random.normal(subkey, n_classes)

    al = AffineLayer(
        weights=weights,
        biases=biases
    )

    return (rc, al)

def load_mnist_pca_data(is_train : bool) -> jax.Array:
    """
    Loads the MNIST PCA data (as prepared in notebook repo) from either the train or test split.

    Args:
        is_train (bool) : Whether the load the train or test data.

    Returns:
        tuple[jax.Array, jax.Array] : The loaded data as JAX arrays (pca data, labels).
    """

    # Select the csv file
    csv_path = f'./data/mnist_pca/{"train" if is_train else "test"}_mnist_pca.csv'

    # Read the csv file
    df = pd.read_csv(csv_path, index_col=0)

    # Extract and convert data
    labels   = jnp.array(df[LABEL].to_numpy())
    pca_data = jnp.array(df.drop(columns=[LABEL]).to_numpy())

    labels = jnp.reshape(labels, (labels.shape[0], 1))

    # Combine data (N,d+1)
    return jnp.block([pca_data, labels])

def execute_run(key : ArrayLike, logger : Logger, data_logger : DataLogger):

    # Initial parameters
    m = 8
    n = 3
    data_dim = 32
    n_classes = 10
    batch_size = 256
    epochs = 1024
    updates_per_epoch = 256
    beta1 = 0.9
    beta2 = 0.99
    alpha = 1e-3
    epsilon = 1e-8


    # Log the parameters
    param_dict = dict(
        n=n,
        m=m,
        data_dim=data_dim,
        n_classes=n_classes,
        batch_size=batch_size,
        epochs=epochs,
        updates_per_epoch=updates_per_epoch,
        beta1=beta1,
        beta2=beta2,
        alpha=alpha,
        epsilon=epsilon
    )

    data_logger.save('param_dict.pkl', param_dict)
    logger.log(f'Parameters: {param_dict}')

    # Initialise the model
    logger.log('Initialising model...')
    key, subkey = jax.random.split(key)
    initial_model = initialise_model(
        key=subkey,
        m=m,
        n=n,
        data_dim=data_dim,
        n_classes=n_classes)
    logger.log(f'Initial model: {initial_model}')
    logger.log('Done.')


    # Load data
    logger.log('Loading MNIST PCA data...')
    train_data = load_mnist_pca_data(is_train=True)
    test_data  = load_mnist_pca_data(is_train=False)

    logger.log(f'Train data shape: {train_data.shape}.')
    logger.log(f'Test  data shape: {test_data.shape }.')

    assert train_data.shape == (60_000, 33)
    assert  test_data.shape == (10_000, 33)
    logger.log('Done.')


    # Photon state used
    photon_input_state = FixedPhotonCountMixedFockState(
        fock_states=jnp.array([[0, 1, 2]]),
        probabilities=jnp.array([1.0])
    )
    logger.log(f'Initial photon input state: {photon_input_state}.')


    # Define how the model works
    def execute_model(
            model : tuple[ReuploadingClements, AffineLayer],
            pca_data  : jax.Array
        ) -> jax.Array:
        """
        The model parameters is executed by first transforming the input photon state through a parameterised reuploading clements.
        The output probability distribution this gives is then transformed via the affine layer and a softmax is applied to give the final q distribution.

        Args:
            model (tuple[ReuploadingClements, AffineLayer]) : The model as a tuple of the two parts (a reuploading clements and an affine layer).
            pca_data (tuple[jax.Array, jax.Array])          : The PCA data of the MNIST data (N,32)

        Returns:
            jax.Array : The predicted probability distribution (q), (N,n_classes)

        """

        rc , al = model

        # With PCA data generate unitaries via clements scheme
        c : Clements = rc.get_clements(data=pca_data)
        u = c.get_unitary()

        # Generate output mixed state
        output_state = apply_unitary_and_measure(u, photon_input_state)

        # Transform output_state probabilities
        q = softmax(al(output_state.probabilities))

        return q


    # Define the loss function
    @jax.jit
    def loss_fn(
            model : tuple[ReuploadingClements, AffineLayer], 
            data  : jax.Array
        ) -> jax.Array:
        """
        The loss itself is the cross entropy of this against a perfect classifier matching a one-hot encoding.

        Args:
            model (tuple[ReuploadingClements, AffineLayer]) : The model as a tuple of the two parts (a reuploading clements and an affine layer).
            data (tuple[jax.Array, jax.Array])              : The data as two matricers: data (N,32) and labels (N,1).

        Returns:
            jax.Array : The mean loss overa all N examples.
        """

        pca_data = data[:,0:32]
        labels   = data[:,32  ].astype(jnp.int32)

        # Execute model
        q = execute_model(model=model, pca_data=pca_data)

        # Calculate loss
        one_hot_labels = jnp.arange(n_classes)[None,:] == labels[:,None]
        p = one_hot_labels

        loss = jnp.mean(cross_entropy(p, q))

        return loss


    # Deffine the accuracy
    @jax.jit
    def accuracy_fn(model, data):
        """
        The accuracy calculated by evaluating the predicted labels then comparing to the data labels.

        Args:
            model (tuple[ReuploadingClements, AffineLayer]) : The model as a tuple of the two parts (a reuploading clements and an affine layer).
            data (tuple[jax.Array, jax.Array])              : The data as two matricers: data (N,32) and labels (N,1).

        Returns:
            jax.Array : The accuracy of the model on the data provided.
        """

        pca_data = data[:,0:32]
        labels   = data[:,32  ].astype(jnp.int32)

        # Execute model
        q = execute_model(model=model, pca_data=pca_data)
        predicted_labels = jnp.argmax(q, axis=-1)

        return accuracy(labels, predicted_labels)



    # Define a way to test the loss and accuracy later
    def get_test_loss(model) -> float:
        return jax.block_until_ready(loss_fn(model,  test_data))

    def get_test_acc(model) -> float:
        return jax.block_until_ready(accuracy_fn(model, test_data))


    # Log the initial test loss and acuracy
    logger.log(f'Initial test loss: {get_test_loss(initial_model):.3e}')
    logger.log(f'Initial test loss: {get_test_acc (initial_model):.3e}')


    # Define the update used during training
    key, subkey = jax.random.split(key)

    @jax.jit
    def update(carry, step):

        # Get a random batch
        batch = get_random_batch(
            key=subkey,
            batch_size=batch_size,
            data=train_data
        )

        model, m1, m2 = carry

        # Calculate the accuracy before the model update
        acc = accuracy_fn(
            model=model,
            data=batch
        )

        # Perform an adam optimisation step        
        model, m1, m2, loss = adam_update(
            model=model,
            m1=m1,
            m2=m2,
            step=step,
            loss_fn=loss_fn,
            data=batch,
            beta1=beta1,
            beta2=beta2,
            alpha=alpha,
            epsilon=epsilon
        )


        return (model, m1, m2), (loss, acc)


    # Execute training
    carry = adam_get_init(initial_model)

    epoch_data = {
        EPOCH      : [],
        TRAIN_LOSS : [],
        TRAIN_ACC  : [],
        TEST_LOSS  : [],
        TEST_ACC   : [],
    }

    batch_data = {
        TRAIN_LOSS : [],
        TRAIN_ACC  : []
    }

    logger.log(f'Starting training for {epochs} epochs...')
    for epoch in range(epochs):

        # Run through an epoch
        index = jnp.arange(updates_per_epoch) + epochs * updates_per_epoch
        carry, (batch_loss, batch_acc) = jax.block_until_ready(jax.lax.scan(update, carry, index))

        model, _, _ = carry

        train_loss = float(jnp.mean(batch_loss))
        train_acc  = float(jnp.mean(batch_acc))
        test_loss  = get_test_loss(model)
        test_acc   = get_test_acc(model)

        # Add tracked epoch data
        epoch_data[EPOCH     ].append(epoch)
        epoch_data[TRAIN_LOSS].append(train_loss)
        epoch_data[TRAIN_ACC ].append(train_acc)
        epoch_data[TEST_LOSS ].append(test_loss)
        epoch_data[TEST_ACC  ].append(test_acc)

        batch_data[TRAIN_LOSS] += [x for x in batch_loss]
        batch_data[TRAIN_ACC ] += [x for x in batch_acc ]

        logger.log(
            f'Epoch {epoch} finished! ' + 
            f'Train loss: {train_loss:3.3e} ' +
            f'Test loss: {  test_loss:3.3e} ' +
            f'Train acc: {  train_acc:1.3f} ' +
            f'Test acc: {    test_acc:1.3f}'
        )


    # Log final models and losses
    data_logger.save('final_model.pkl', model)
    logger.log(f'Saved final model: {model}.')

    data_logger.save_df('batch_data.csv', pd.DataFrame(batch_data))
    data_logger.save_df('epoch_data.csv', pd.DataFrame(epoch_data))

        



def main():
    # Setup output folder
    output_folder = str(
        pathlib.Path.home()
        /'work'
        /'cweb'
        /'mnist_classification_initial'
    )

    # Initialise logger
    logger = Logger(output_folder)
    logger.log('Running "MNIST classification initial"...')

    for rep in range(10):

        logger.log(f'Executing repetition {rep}...')

        rep_folder = os.path.join(output_folder, f'{rep}')
        data_logger = DataLogger(rep_folder)

        # Execute the run
        execute_run(
            key=jax.random.key(rep),
            logger=logger,
            data_logger=data_logger)

        logger.log(f'Finished repetition {rep}!')

    logger.log('Finished!')

if __name__ == '__main__':
    main()